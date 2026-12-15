// Copyright The OpenTelemetry Authors
// SPDX-License-Identifier: Apache-2.0

//! Test-only `kernel-processor` guest fixture.
//!
//! This component deliberately contains behavior that normal plugins should
//! not copy: structured initialization failures, panics, infinite loops,
//! oversized allocations and strings, clone/filter floods, lifecycle clock
//! waits, and log value editing contract violations.

use serde::Deserialize;
use std::sync::Mutex;
use wasm_guest_sdk::{
    AttrScope, InitError, Lifecycle, LogLevel, Output, OutputInfoError, Pdata, Plugin, Replacement,
    SelectedValue, ValueEdit, ValuePrefilter, ValueSelection, ValueTarget, add_value_edits,
    apply_value_edits, clone_pdata, compile_value_prefilter, counter_add, export_plugin,
    filter_by_attribute_eq, get_config, get_output_info, log, select_string_values,
    stage_value_edits,
};

struct TestPlugin;

const BALLOON_BYTES: usize = 256 * 1024 * 1024;

/// Log value edit failure path exercised by `process`.
#[derive(Clone, Copy)]
enum EditFault {
    /// Replay a value ID from the previous call's selection.
    StaleId,
    /// Stage two overlapping edits on the first selected value.
    Overlap,
    /// Keep the selection in guest state instead of applying or dropping it.
    RetainSelection,
    /// Stage more replacement text than the host allows per selection.
    TextFlood,
}

struct PluginState {
    spin_in_process: bool,
    sleep_in_process: bool,
    retain_pdata: bool,
    retained_pdata: Option<Pdata>,
    outputs: Option<Vec<Option<String>>>,
    oversized_output_port: bool,
    discover_outputs: Option<ExpectedOutputInfo>,
    filter_clones: Option<FilterClones>,
    edit_fault: Option<EditFault>,
    edit_demo_value: bool,
    prefilter: Option<ValuePrefilter>,
    previous_value_id: Option<u64>,
    retained_selection: Option<ValueSelection>,
}

/// Clone and filter the input `count` times in one `process` call, keeping
/// every filtered clone alive until return when `retain` is set.
#[derive(Clone, Copy, Deserialize)]
struct FilterClones {
    count: u32,
    retain: bool,
}

#[derive(Clone, Deserialize)]
struct ExpectedOutputInfo {
    connected_ports: Vec<String>,
    default_port: Option<String>,
    max_outputs_per_call: u32,
}

// Keep state in component memory across distinct wasip3 async task contexts.
// The host serializes calls for each store; the mutex also keeps accesses safe
// if that runtime behavior changes.
static PLUGIN_STATE: Mutex<PluginState> = Mutex::new(PluginState {
    spin_in_process: false,
    sleep_in_process: false,
    retain_pdata: false,
    retained_pdata: None,
    outputs: None,
    oversized_output_port: false,
    discover_outputs: None,
    filter_clones: None,
    edit_fault: None,
    edit_demo_value: false,
    prefilter: None,
    previous_value_id: None,
    retained_selection: None,
});

#[derive(Default, Deserialize)]
#[serde(default)]
struct PluginConfig {
    fail_init: bool,
    panic_init: bool,
    spin: bool,
    sleep_init: bool,
    sleep_process: bool,
    retain_pdata: bool,
    balloon: bool,
    large_log: bool,
    large_counter: bool,
    at_copy_limit: bool,
    copy_flood: bool,
    outputs: Option<Vec<Option<String>>>,
    oversized_output_port: bool,
    discover_outputs: Option<ExpectedOutputInfo>,
    filter_clones: Option<FilterClones>,
    edit_stale_id: bool,
    edit_overlap: bool,
    retain_selection: bool,
    edit_text_flood: bool,
    edit_demo_value: bool,
}

impl PluginConfig {
    fn edit_fault(&self) -> Option<EditFault> {
        if self.edit_stale_id {
            Some(EditFault::StaleId)
        } else if self.edit_overlap {
            Some(EditFault::Overlap)
        } else if self.retain_selection {
            Some(EditFault::RetainSelection)
        } else if self.edit_text_flood {
            Some(EditFault::TextFlood)
        } else {
            None
        }
    }
}

fn mask_edit(id: u64, start: u32, end: u32) -> ValueEdit {
    ValueEdit {
        id,
        start,
        end,
        replacement: Replacement::Mask(b'#'),
    }
}

async fn select_bodies(data: Pdata) -> Option<(ValueSelection, Vec<SelectedValue>)> {
    // Take the prefilter so the mutex isn't held across the host call.
    let prefilter = PLUGIN_STATE
        .lock()
        .expect("plugin state mutex poisoned")
        .prefilter
        .take()
        .expect("initialize compiles the prefilter");
    let result = select_string_values(data, &prefilter, vec![ValueTarget::Body]).await;
    PLUGIN_STATE
        .lock()
        .expect("plugin state mutex poisoned")
        .prefilter = Some(prefilter);
    result.ok()
}

async fn run_edit_fault(data: Pdata, fault: EditFault) -> Option<Pdata> {
    let (selection, values) = select_bodies(data).await?;
    let first_id = values.first().map(|value| value.id)?;
    match fault {
        EditFault::StaleId => {
            let previous = PLUGIN_STATE
                .lock()
                .expect("plugin state mutex poisoned")
                .previous_value_id
                .replace(first_id);
            if let Some(previous) = previous {
                let _ = add_value_edits(&selection, vec![mask_edit(previous, 0, 1)]).await;
            }
        }
        EditFault::Overlap => {
            let _ = add_value_edits(
                &selection,
                vec![mask_edit(first_id, 0, 2), mask_edit(first_id, 1, 3)],
            )
            .await;
        }
        EditFault::RetainSelection => {
            PLUGIN_STATE
                .lock()
                .expect("plugin state mutex poisoned")
                .retained_selection = Some(selection);
            return None;
        }
        EditFault::TextFlood => {
            let replacement = "x".repeat(4096);
            let len = values[0].text.len() as u32;
            let edits = (0..len)
                .map(|start| ValueEdit {
                    id: first_id,
                    start,
                    end: start + 1,
                    replacement: Replacement::Text(replacement.clone()),
                })
                .collect();
            let selection = stage_value_edits(selection, edits).await.ok()?;
            return apply_value_edits(selection).await.ok();
        }
    }
    apply_value_edits(selection).await.ok()
}

/// Apply a fixed edit to the synthetic value used by the integration test.
async fn edit_demo_value(data: Pdata) -> Option<Pdata> {
    let (selection, values) = select_bodies(data).await?;
    let edits = values
        .into_iter()
        .filter(|value| value.text == "DEMO-SECRET")
        .map(|value| ValueEdit {
            id: value.id,
            start: 5,
            end: 11,
            replacement: Replacement::Text(String::from("EDITED")),
        })
        .collect();
    let selection = stage_value_edits(selection, edits).await.ok()?;
    apply_value_edits(selection).await.ok()
}

impl Plugin for TestPlugin {
    async fn process(data: Pdata) -> Vec<Output> {
        let (
            spin_in_process,
            sleep_in_process,
            retain_pdata,
            outputs,
            oversized_output_port,
            discovery,
            filter_clones,
            edit_fault,
            edit_demo,
        ) = {
            let state = PLUGIN_STATE.lock().expect("plugin state mutex poisoned");
            (
                state.spin_in_process,
                state.sleep_in_process,
                state.retain_pdata,
                state.outputs.clone(),
                state.oversized_output_port,
                state.discover_outputs.clone(),
                state.filter_clones,
                state.edit_fault,
                state.edit_demo_value,
            )
        };
        if let Some(fault) = edit_fault {
            return run_edit_fault(data, fault)
                .await
                .map(|data| Output { port: None, data })
                .into_iter()
                .collect();
        }
        if edit_demo {
            return edit_demo_value(data)
                .await
                .map(|data| Output { port: None, data })
                .into_iter()
                .collect();
        }
        if spin_in_process {
            let mut spin: u64 = 0;
            loop {
                spin = spin.wrapping_add(1);
                core::hint::black_box(spin);
            }
        }
        if sleep_in_process {
            std::thread::sleep(std::time::Duration::from_millis(25));
        }
        if retain_pdata {
            PLUGIN_STATE
                .lock()
                .expect("plugin state mutex poisoned")
                .retained_pdata = Some(data);
            return Vec::new();
        }
        if let Some(FilterClones { count, retain }) = filter_clones {
            let mut retained = Vec::new();
            for _ in 0..count {
                let filtered = filter_by_attribute_eq(
                    clone_pdata(&data).await,
                    AttrScope::Record,
                    String::from("severity_text"),
                    String::from("ERROR"),
                )
                .await;
                if retain {
                    retained.push(filtered);
                }
            }
            drop(retained);
            return vec![Output { port: None, data }];
        }
        if oversized_output_port {
            return vec![Output {
                port: Some("p".repeat(32 * 1024)),
                data,
            }];
        }
        if let Some(expected) = discovery {
            let info = get_output_info()
                .await
                .expect("wiring available during process");
            assert_eq!(info.connected_ports, expected.connected_ports);
            assert_eq!(info.default_port, expected.default_port);
            assert_eq!(info.max_outputs_per_call, expected.max_outputs_per_call);
            let mut outputs = Vec::new();
            for port in info
                .connected_ports
                .into_iter()
                .take(info.max_outputs_per_call as usize)
            {
                outputs.push(Output {
                    port: Some(port),
                    data: clone_pdata(&data).await,
                });
            }
            return outputs;
        }
        if let Some(ports) = outputs {
            let mut outputs = Vec::with_capacity(ports.len());
            for port in ports {
                outputs.push(Output {
                    port,
                    data: clone_pdata(&data).await,
                });
            }
            return outputs;
        }
        vec![Output {
            port: None,
            data: filter_by_attribute_eq(
                data,
                AttrScope::Record,
                String::from("severity_text"),
                String::from("ERROR"),
            )
            .await,
        }]
    }
}

impl Lifecycle for TestPlugin {
    async fn initialize() -> Result<(), InitError> {
        let config = get_config::<Option<PluginConfig>>()
            .await
            .map_err(|error| InitError {
                message: format!("test-plugin: {error}"),
            })?
            .unwrap_or_default();
        log(
            LogLevel::Info,
            String::from("test-plugin initialize: configuration loaded"),
        )
        .await;

        if config.fail_init {
            return Err(InitError {
                message: String::from("test-plugin: fail_init=true in plugin config"),
            });
        }
        if config.panic_init {
            panic!("test-plugin: panic_init=true in plugin config");
        }
        if config.sleep_init {
            std::thread::sleep(std::time::Duration::from_millis(25));
        }
        if config.discover_outputs.is_some() {
            assert!(matches!(
                get_output_info().await,
                Err(OutputInfoError::Unavailable)
            ));
        }
        let edit_fault = config.edit_fault();
        let needs_prefilter = edit_fault.is_some() || config.edit_demo_value;
        {
            let mut state = PLUGIN_STATE.lock().expect("plugin state mutex poisoned");
            state.spin_in_process = config.spin;
            state.sleep_in_process = config.sleep_process;
            state.retain_pdata = config.retain_pdata;
            state.edit_fault = edit_fault;
            state.outputs = config.outputs;
            state.oversized_output_port = config.oversized_output_port;
            state.discover_outputs = config.discover_outputs;
            state.filter_clones = config.filter_clones;
            state.edit_demo_value = config.edit_demo_value;
        }
        if needs_prefilter {
            let pattern = if config.edit_demo_value {
                "DEMO-"
            } else {
                "(?s)."
            };
            let prefilter = compile_value_prefilter(vec![String::from(pattern)], Vec::new())
                .await
                .map_err(|error| InitError {
                    message: format!("test-plugin: prefilter rejected: {error:?}"),
                })?;
            PLUGIN_STATE
                .lock()
                .expect("plugin state mutex poisoned")
                .prefilter = Some(prefilter);
        }
        if config.balloon {
            let mut balloon: Vec<u8> = Vec::new();
            return match balloon.try_reserve(BALLOON_BYTES) {
                Err(_) => Err(InitError {
                    message: String::from("test-plugin: host refused an over-cap allocation"),
                }),
                Ok(()) => Err(InitError {
                    message: String::from("test-plugin: host allowed an over-cap allocation"),
                }),
            };
        }

        if config.large_log || config.large_counter {
            let len = 16 * 1024 + usize::from(!config.at_copy_limit);
            let message = "x".repeat(len);
            if config.large_log {
                log(LogLevel::Info, message).await;
            } else {
                counter_add(message, 1).await;
            }
        }
        if config.copy_flood {
            for _ in 0..2_001 {
                counter_add(String::new(), 0).await;
            }
            let name = "x".repeat(16 * 1024);
            for _ in 0..129 {
                counter_add(name.clone(), 0).await;
            }
        }

        counter_add(String::from("test_plugin.initialize"), 1).await;
        Ok(())
    }
}

export_plugin!(TestPlugin);
