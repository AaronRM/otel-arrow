// Copyright The OpenTelemetry Authors
// SPDX-License-Identifier: Apache-2.0

//! Native log value selection and editing. Diagnostics must not include
//! value text, attribute keys, replacements, or patterns.

use std::ops::Range;
use std::sync::Arc;

use arrow::array::{
    Array, ArrayData, ArrayRef, AsArray, PrimitiveArray, RecordBatch, StringBuilder, StructArray,
};
use arrow::buffer::Buffer;
use arrow::datatypes::{DataType, Field, Fields, Schema, UInt8Type};
use otel_arrow_dfe_pdata::OtapArrowRecords;
use otel_arrow_dfe_pdata::arrays::StringArrayAccessor;
use otel_arrow_dfe_pdata::otap::transform::transport_optimize::remove_transport_optimized_encodings;
use otel_arrow_dfe_pdata::otlp::attributes::AttributeValueType;
use otel_arrow_dfe_pdata::proto::opentelemetry::arrow::v1::ArrowPayloadType;
use otel_arrow_dfe_pdata::schema::consts;
use regex::{RegexSet, RegexSetBuilder};

use crate::bindings::otel::otap_dataflow_plugin::otel_kernels::{
    PrefilterError, Replacement, SelectedValue, ValueEdit, ValueEditError, ValueTarget,
};

pub(crate) const MAX_PREFILTER_PATTERNS: usize = 64;
pub(crate) const MAX_PREFILTER_PATTERN_LEN: usize = 4096;
const PREFILTER_PROGRAM_SIZE_LIMIT: usize = 1024 * 1024;
const PREFILTER_DFA_CACHE_LIMIT: usize = 2 * 1024 * 1024;
pub(crate) const MAX_LIVE_PREFILTERS: usize = 4;
pub(crate) const MAX_PREFILTER_COMPILES_PER_GUEST_CALL: u32 = 4;
const MAX_EXAMINED_ROWS_PER_GUEST_CALL: usize = 131_072;
pub(crate) const MAX_EXAMINED_VALUE_BYTES_PER_GUEST_CALL: usize = 16 * 1024 * 1024;
pub(crate) const MAX_SELECTED_VALUE_BYTES_PER_GUEST_CALL: usize = 8 * 1024 * 1024;
pub(crate) const MAX_SELECTED_VALUES_PER_GUEST_CALL: usize = 65_536;
pub(crate) const MAX_EDITS_PER_SELECTION: usize = 131_072;
pub(crate) const MAX_REPLACEMENT_TEXT_BYTES_PER_SELECTION: usize = 1024 * 1024;

// `stage_value_edits` in the guest SDK sizes `add-value-edits` calls with
// these constants; keep them consistent with the host's lifted type and budget.
const _: () = {
    assert!(size_of::<ValueEdit>() <= otel_arrow_dfe_wasm_guest_sdk::VALUE_EDIT_LIFT_COST);
    assert!(
        otel_arrow_dfe_wasm_guest_sdk::VALUE_EDIT_CHUNK_BYTES
            < crate::host::MAX_GUEST_HOSTCALL_BYTES
    );
};

/// Every value target, in selection (and therefore ID) order.
const TARGETS: [ValueTarget; 4] = [
    ValueTarget::Body,
    ValueTarget::RecordAttribute,
    ValueTarget::ScopeAttribute,
    ValueTarget::ResourceAttribute,
];

/// The logs payload holding the attributes for `target`, or `None` for
/// bodies, which live in the root logs batch.
fn attribute_payload(target: ValueTarget) -> Option<ArrowPayloadType> {
    match target {
        ValueTarget::Body => None,
        ValueTarget::RecordAttribute => Some(ArrowPayloadType::LogAttrs),
        ValueTarget::ScopeAttribute => Some(ArrowPayloadType::ScopeAttrs),
        ValueTarget::ResourceAttribute => Some(ArrowPayloadType::ResourceAttrs),
    }
}

/// A guest violated the kernel contract. The host turns this into a trap.
///
/// Messages identify the rule that was broken and may include IDs or byte
/// offsets, but never value text, attribute keys, replacement text, or
/// patterns.
#[derive(Debug)]
pub(crate) struct ContractViolation(pub(crate) String);

impl std::fmt::Display for ContractViolation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

/// Host-owned compiled prefilter behind a `value-prefilter` resource handle.
pub struct ValuePrefilter {
    values: RegexSet,
    keys: RegexSet,
}

impl ValuePrefilter {
    fn has_key_patterns(&self) -> bool {
        !self.keys.is_empty()
    }

    fn selects(&self, key: Option<&str>, text: &str) -> bool {
        self.values.is_match(text) || key.is_some_and(|key| self.keys.is_match(key))
    }
}

/// Host state behind a `value-selection` resource.
pub struct ValueSelection {
    state: SelectionState,
}

enum SelectionState {
    Open(OpenSelection),
    Failed(ValueEditError),
}

struct OpenSelection {
    otap_batch: OtapArrowRecords,
    /// ID of the first selected value; selected value `i` has ID
    /// `first_id + i`.
    first_id: u64,
    /// Location of each selected value, grouped by target in [`TARGETS`]
    /// order and in ascending row order within a target.
    values: Vec<ValueLocation>,
    /// Staged edits, sorted by (selection index, start) and non-overlapping.
    edits: Vec<StagedEdit>,
    /// Concatenated replacement text referenced by `StagedReplacement::Text`.
    replacement_text: String,
}

#[derive(Clone, Copy)]
struct ValueLocation {
    target: ValueTarget,
    row: usize,
}

struct StagedEdit {
    /// Index into `OpenSelection::values`.
    value: usize,
    start: usize,
    end: usize,
    replacement: StagedReplacement,
}

enum StagedReplacement {
    /// Repeat this printable ASCII character over the replaced range.
    Mask(char),
    /// Insert `OpenSelection::replacement_text[start..end]`.
    Text { start: u32, end: u32 },
}

/// The string value column for one target of a logs batch, with the
/// columns that decide which rows are eligible.
struct ValueColumns<'a> {
    len: usize,
    /// The body struct, whose row validity also gates eligibility (bodies
    /// only).
    body: Option<&'a StructArray>,
    types: &'a PrimitiveArray<UInt8Type>,
    /// Attribute keys (attributes only).
    keys: Option<StringArrayAccessor<'a>>,
    strings: StringArrayAccessor<'a>,
}

impl<'a> ValueColumns<'a> {
    /// The text of `row` if it is an eligible, non-empty string value.
    fn eligible_text(&self, row: usize) -> Option<&'a str> {
        let text = self.strings.str_at(row).filter(|text| !text.is_empty())?;
        let valid = self.body.is_none_or(|body| body.is_valid(row))
            && self.types.is_valid(row)
            && self.types.value(row) == AttributeValueType::Str as u8;
        valid.then_some(text)
    }
}

/// Locate the string value column for `target`, if `otap_batch` is a logs
/// batch that has one.
fn value_columns(
    otap_batch: &OtapArrowRecords,
    target: ValueTarget,
) -> Result<Option<ValueColumns<'_>>, ValueEditError> {
    if !matches!(otap_batch, OtapArrowRecords::Logs(_)) {
        return Ok(None);
    }
    let (len, body, types, keys, str_column) = match attribute_payload(target) {
        None => {
            let Some(body) = otap_batch
                .root_record_batch()
                .and_then(|root| root.column_by_name(consts::BODY))
            else {
                return Ok(None);
            };
            let body = body.as_struct_opt().ok_or(ValueEditError::MalformedBatch)?;
            let Some(str_column) = body.column_by_name(consts::ATTRIBUTE_STR) else {
                return Ok(None);
            };
            let types = body.column_by_name(consts::ATTRIBUTE_TYPE);
            (body.len(), Some(body), types, None, str_column)
        }
        Some(payload_type) => {
            let Some(batch) = otap_batch.get(payload_type) else {
                return Ok(None);
            };
            let Some(str_column) = batch.column_by_name(consts::ATTRIBUTE_STR) else {
                return Ok(None);
            };
            let keys = batch
                .column_by_name(consts::ATTRIBUTE_KEY)
                .ok_or(ValueEditError::MalformedBatch)?;
            let types = batch.column_by_name(consts::ATTRIBUTE_TYPE);
            (batch.num_rows(), None, types, Some(keys), str_column)
        }
    };
    let types = types
        .and_then(|column| column.as_primitive_opt::<UInt8Type>())
        .ok_or(ValueEditError::MalformedBatch)?;
    if types.len() != len || str_column.len() != len || keys.is_some_and(|keys| keys.len() != len) {
        return Err(ValueEditError::MalformedBatch);
    }
    let strings =
        StringArrayAccessor::try_new(str_column).map_err(|_| ValueEditError::MalformedBatch)?;
    let keys = keys
        .map(StringArrayAccessor::try_new)
        .transpose()
        .map_err(|_| ValueEditError::MalformedBatch)?;
    Ok(Some(ValueColumns {
        len,
        body,
        types,
        keys,
        strings,
    }))
}

/// Per-instance access flag, ID allocator, and per-guest-call budgets for
/// the log value kernels.
pub(crate) struct ValueAccess {
    enabled: bool,
    next_id: u64,
    live_prefilters: usize,
    compiles_this_call: u32,
    examined_rows: usize,
    examined_bytes: usize,
    selected_bytes: usize,
    selected_values: usize,
}

impl ValueAccess {
    pub(crate) fn new(enabled: bool) -> Self {
        Self {
            enabled,
            next_id: 0,
            live_prefilters: 0,
            compiles_this_call: 0,
            examined_rows: 0,
            examined_bytes: 0,
            selected_bytes: 0,
            selected_values: 0,
        }
    }

    pub(crate) fn enabled(&self) -> bool {
        self.enabled
    }

    /// Reset per-guest-call budgets. The ID allocator and live prefilter
    /// count persist for the instance's lifetime.
    pub(crate) fn begin_guest_call(&mut self) {
        self.compiles_this_call = 0;
        self.examined_rows = 0;
        self.examined_bytes = 0;
        self.selected_bytes = 0;
        self.selected_values = 0;
    }

    /// Compile a prefilter, enforcing access and limits. On success the
    /// caller must store the prefilter in the resource table and later
    /// report its drop with [`ValueAccess::prefilter_dropped`].
    pub(crate) fn compile(
        &mut self,
        value_patterns: &[String],
        key_patterns: &[String],
    ) -> Result<ValuePrefilter, PrefilterError> {
        if !self.enabled {
            return Err(PrefilterError::AccessDisabled);
        }
        if self.compiles_this_call >= MAX_PREFILTER_COMPILES_PER_GUEST_CALL
            || self.live_prefilters >= MAX_LIVE_PREFILTERS
            || value_patterns.len().saturating_add(key_patterns.len()) > MAX_PREFILTER_PATTERNS
            || value_patterns
                .iter()
                .chain(key_patterns)
                .any(|pattern| pattern.len() > MAX_PREFILTER_PATTERN_LEN)
        {
            return Err(PrefilterError::LimitExceeded);
        }
        self.compiles_this_call += 1;
        let prefilter = ValuePrefilter {
            values: compile_pattern_set(value_patterns)?,
            keys: compile_pattern_set(key_patterns)?,
        };
        self.live_prefilters += 1;
        Ok(prefilter)
    }

    pub(crate) fn prefilter_dropped(&mut self) {
        self.live_prefilters = self.live_prefilters.saturating_sub(1);
    }

    pub(crate) fn select(
        &mut self,
        otap_batch: OtapArrowRecords,
        prefilter: &ValuePrefilter,
        targets: &[ValueTarget],
    ) -> Result<(ValueSelection, Vec<SelectedValue>), ValueEditError> {
        if !matches!(otap_batch, OtapArrowRecords::Logs(_)) {
            return Err(ValueEditError::UnsupportedSignal);
        }
        let first_id = self.next_id;
        let mut values = Vec::new();
        let mut selected = Vec::new();
        for target in TARGETS {
            if !targets.contains(&target) {
                continue;
            }
            let Some(columns) = value_columns(&otap_batch, target)? else {
                continue;
            };
            // Charge the full column before scanning: even null rows cost
            // work, and applying edits may walk the column again.
            self.examined_rows = self.examined_rows.saturating_add(columns.len);
            if self.examined_rows > MAX_EXAMINED_ROWS_PER_GUEST_CALL {
                return Err(ValueEditError::LimitExceeded);
            }
            for row in 0..columns.len {
                // Charge every stored string, not only eligible values:
                // `apply` copies the whole column, so this also bounds
                // rewrite work.
                if let Some(stored) = columns.strings.str_at(row) {
                    self.charge_examined(stored.len())?;
                }
                let Some(text) = columns.eligible_text(row) else {
                    continue;
                };
                let key = match &columns.keys {
                    Some(keys) => Some(keys.str_at(row).ok_or(ValueEditError::MalformedBatch)?),
                    None => None,
                };
                if let Some(key) = key
                    && prefilter.has_key_patterns()
                {
                    self.charge_examined(key.len())?;
                }
                if !prefilter.selects(key, text) {
                    continue;
                }
                self.selected_values += 1;
                self.selected_bytes = self
                    .selected_bytes
                    .saturating_add(text.len())
                    .saturating_add(key.map_or(0, str::len));
                if self.selected_values > MAX_SELECTED_VALUES_PER_GUEST_CALL
                    || self.selected_bytes > MAX_SELECTED_VALUE_BYTES_PER_GUEST_CALL
                {
                    return Err(ValueEditError::LimitExceeded);
                }
                let id = first_id
                    .checked_add(selected.len() as u64)
                    .ok_or(ValueEditError::LimitExceeded)?;
                values.push(ValueLocation { target, row });
                selected.push(SelectedValue {
                    id,
                    target,
                    key: key.map(str::to_owned),
                    text: text.to_owned(),
                });
            }
        }
        self.next_id = first_id
            .checked_add(selected.len() as u64)
            .ok_or(ValueEditError::LimitExceeded)?;
        let selection = ValueSelection {
            state: SelectionState::Open(OpenSelection {
                otap_batch,
                first_id,
                values,
                edits: Vec::new(),
                replacement_text: String::new(),
            }),
        };
        Ok((selection, selected))
    }

    fn charge_examined(&mut self, bytes: usize) -> Result<(), ValueEditError> {
        self.examined_bytes = self.examined_bytes.saturating_add(bytes);
        if self.examined_bytes > MAX_EXAMINED_VALUE_BYTES_PER_GUEST_CALL {
            return Err(ValueEditError::LimitExceeded);
        }
        Ok(())
    }
}

fn compile_pattern_set(patterns: &[String]) -> Result<RegexSet, PrefilterError> {
    RegexSetBuilder::new(patterns)
        .size_limit(PREFILTER_PROGRAM_SIZE_LIMIT)
        .dfa_size_limit(PREFILTER_DFA_CACHE_LIMIT)
        .build()
        .map_err(|error| match error {
            regex::Error::CompiledTooBig(_) => PrefilterError::TooComplex,
            _ => PrefilterError::InvalidSyntax,
        })
}

fn unknown_value_id(id: u64) -> ContractViolation {
    ContractViolation(format!(
        "value edit references unknown or stale value id {id}"
    ))
}

impl ValueSelection {
    pub(crate) fn rewrite_input(&self) -> Option<&OtapArrowRecords> {
        match &self.state {
            SelectionState::Open(open) if !open.edits.is_empty() => Some(&open.otap_batch),
            _ => None,
        }
    }

    /// Outer errors trap; inner errors discard the batch.
    pub(crate) fn add_edits(
        &mut self,
        edits: Vec<ValueEdit>,
    ) -> Result<Result<(), ValueEditError>, ContractViolation> {
        let open = match &mut self.state {
            SelectionState::Open(open) => open,
            SelectionState::Failed(error) => return Ok(Err(*error)),
        };
        if edits.is_empty() {
            return Ok(Ok(()));
        }

        let text_bytes: usize = edits
            .iter()
            .map(|edit| match &edit.replacement {
                Replacement::Text(text) => text.len(),
                Replacement::Mask(_) => 0,
            })
            .sum();
        if open.edits.len().saturating_add(edits.len()) > MAX_EDITS_PER_SELECTION
            || open.replacement_text.len().saturating_add(text_bytes)
                > MAX_REPLACEMENT_TEXT_BYTES_PER_SELECTION
        {
            self.state = SelectionState::Failed(ValueEditError::LimitExceeded);
            return Ok(Err(ValueEditError::LimitExceeded));
        }

        let mut columns: [Option<ValueColumns<'_>>; TARGETS.len()] = Default::default();
        for edit in edits {
            let value_index = edit
                .id
                .checked_sub(open.first_id)
                .and_then(|offset| usize::try_from(offset).ok())
                .filter(|index| *index < open.values.len())
                .ok_or_else(|| unknown_value_id(edit.id))?;
            let start = edit.start as usize;
            let end = edit.end as usize;
            if let Some(last) = open.edits.last()
                && (value_index < last.value || (value_index == last.value && start < last.end))
            {
                return Err(ContractViolation(format!(
                    "value edits must be sorted by id and start and must not overlap \
                     (id {}, range {start}..{end})",
                    edit.id
                )));
            }
            if start >= end {
                return Err(ContractViolation(format!(
                    "value edit range must be non-empty (id {}, range {start}..{end})",
                    edit.id
                )));
            }
            let location = open.values[value_index];
            let slot = &mut columns[target_index(location.target)];
            if slot.is_none() {
                *slot = value_columns(&open.otap_batch, location.target)
                    .ok()
                    .flatten();
            }
            let text = slot
                .as_ref()
                .and_then(|columns| columns.strings.str_at(location.row))
                .ok_or_else(|| {
                    ContractViolation(format!(
                        "value selection lost the column of value id {}",
                        edit.id
                    ))
                })?;
            if end > text.len() {
                return Err(ContractViolation(format!(
                    "value edit range is out of bounds (id {}, range {start}..{end}, length {})",
                    edit.id,
                    text.len()
                )));
            }
            if !text.is_char_boundary(start) || !text.is_char_boundary(end) {
                return Err(ContractViolation(format!(
                    "value edit range is not on UTF-8 character boundaries (id {}, range {start}..{end})",
                    edit.id
                )));
            }
            let replacement = match edit.replacement {
                Replacement::Mask(byte) => {
                    if !(0x20..=0x7e).contains(&byte) {
                        return Err(ContractViolation(format!(
                            "value edit mask byte must be printable ASCII (id {}, byte {byte:#04x})",
                            edit.id
                        )));
                    }
                    StagedReplacement::Mask(char::from(byte))
                }
                Replacement::Text(text) => {
                    // Bounded by MAX_REPLACEMENT_TEXT_BYTES_PER_SELECTION above.
                    let start = open.replacement_text.len() as u32;
                    open.replacement_text.push_str(&text);
                    StagedReplacement::Text {
                        start,
                        end: open.replacement_text.len() as u32,
                    }
                }
            };
            open.edits.push(StagedEdit {
                value: value_index,
                start,
                end,
                replacement,
            });
        }
        Ok(Ok(()))
    }

    pub(crate) fn apply(self) -> Result<OtapArrowRecords, ValueEditError> {
        match self.state {
            SelectionState::Failed(error) => Err(error),
            SelectionState::Open(open) if open.edits.is_empty() => Ok(open.otap_batch),
            SelectionState::Open(open) => open.rewrite(),
        }
    }
}

fn target_index(target: ValueTarget) -> usize {
    match target {
        ValueTarget::Body => 0,
        ValueTarget::RecordAttribute => 1,
        ValueTarget::ScopeAttribute => 2,
        ValueTarget::ResourceAttribute => 3,
    }
}

impl OpenSelection {
    fn rewrite(self) -> Result<OtapArrowRecords, ValueEditError> {
        let OpenSelection {
            mut otap_batch,
            values,
            edits,
            replacement_text,
            ..
        } = self;
        // Original columns stay alive until the overlap check completes, so
        // their addresses cannot be reused by the output.
        let mut originals = Vec::new();
        let mut sensitive = Vec::new();
        // Edits are sorted by selection index, and selection indices are
        // grouped by target, so each target's edits are contiguous.
        let mut remaining = edits.as_slice();
        while let Some(first) = remaining.first() {
            let target = values[first.value].target;
            let count = remaining
                .iter()
                .take_while(|edit| values[edit.value].target == target)
                .count();
            let (target_edits, rest) = remaining.split_at(count);
            let edited = EditedColumn {
                values: &values,
                edits: target_edits,
                replacement_text: &replacement_text,
            };
            let original = match attribute_payload(target) {
                None => rewrite_bodies(&mut otap_batch, &edited, &mut sensitive)?,
                Some(payload_type) => {
                    rewrite_attributes(&mut otap_batch, payload_type, &edited, &mut sensitive)?
                }
            };
            originals.push(original);
            remaining = rest;
        }
        if batch_overlaps(&otap_batch, &sensitive) {
            return Err(ValueEditError::RewriteFailed);
        }
        drop(originals);
        Ok(otap_batch)
    }
}

/// The staged edits for one target's string column.
struct EditedColumn<'a> {
    values: &'a [ValueLocation],
    edits: &'a [StagedEdit],
    replacement_text: &'a str,
}

impl EditedColumn<'_> {
    /// Rebuild `old` with the edits applied, recording the address ranges of
    /// its original value bytes in `sensitive`. Keeps the original encoding
    /// when it can represent the new values; a plain string column is
    /// always valid for log string value fields.
    fn rebuild(
        &self,
        old: &ArrayRef,
        sensitive: &mut Vec<Range<usize>>,
    ) -> Result<ArrayRef, ValueEditError> {
        let strings =
            StringArrayAccessor::try_new(old).map_err(|_| ValueEditError::RewriteFailed)?;
        string_value_ranges(&old.to_data(), sensitive);
        let new: ArrayRef = rebuild_strings(&strings, old.len(), self)?;
        Ok(if old.data_type() == &DataType::Utf8 {
            new
        } else {
            arrow_cast::cast(&new, old.data_type()).unwrap_or(new)
        })
    }
}

/// Replace the root logs batch's body `str` column. Returns the original
/// column.
fn rewrite_bodies(
    otap_batch: &mut OtapArrowRecords,
    edited: &EditedColumn<'_>,
    sensitive: &mut Vec<Range<usize>>,
) -> Result<ArrayRef, ValueEditError> {
    let root_type = otap_batch.root_payload_type();
    let root = otap_batch
        .root_record_batch()
        .ok_or(ValueEditError::RewriteFailed)?
        .clone();
    let body_index = root
        .schema()
        .index_of(consts::BODY)
        .map_err(|_| ValueEditError::RewriteFailed)?;
    let body = root
        .column(body_index)
        .as_struct_opt()
        .ok_or(ValueEditError::RewriteFailed)?
        .clone();
    let (str_index, str_field) = body
        .fields()
        .find(consts::ATTRIBUTE_STR)
        .map(|(index, field)| (index, field.clone()))
        .ok_or(ValueEditError::RewriteFailed)?;
    let old_str = body.column(str_index).clone();
    let new_str = edited.rebuild(&old_str, sensitive)?;

    let mut body_fields: Vec<Arc<Field>> = body.fields().iter().cloned().collect();
    body_fields[str_index] = Arc::new(
        str_field
            .as_ref()
            .clone()
            .with_data_type(new_str.data_type().clone()),
    );
    let (_, mut body_columns, body_nulls) = body.into_parts();
    body_columns[str_index] = new_str;
    let new_body = StructArray::try_new(Fields::from(body_fields), body_columns, body_nulls)
        .map_err(|_| ValueEditError::RewriteFailed)?;
    let new_root = replace_column(&root, body_index, Arc::new(new_body))?;
    otap_batch
        .set(root_type, new_root)
        .map_err(|_| ValueEditError::RewriteFailed)?;
    Ok(old_str)
}

/// Replace the `str` column of one attributes payload. Returns the original
/// column.
fn rewrite_attributes(
    otap_batch: &mut OtapArrowRecords,
    payload_type: ArrowPayloadType,
    edited: &EditedColumn<'_>,
    sensitive: &mut Vec<Range<usize>>,
) -> Result<ArrayRef, ValueEditError> {
    let batch = otap_batch
        .get(payload_type)
        .ok_or(ValueEditError::RewriteFailed)?;
    // Decode parent IDs before edits change the equality runs used by
    // transport delta encoding.
    let batch = remove_transport_optimized_encodings(payload_type, batch)
        .map_err(|_| ValueEditError::RewriteFailed)?;
    let str_index = batch
        .schema()
        .index_of(consts::ATTRIBUTE_STR)
        .map_err(|_| ValueEditError::RewriteFailed)?;
    let old_str = batch.column(str_index).clone();
    let new_str = edited.rebuild(&old_str, sensitive)?;
    let new_batch = replace_column(&batch, str_index, new_str)?;
    drop(batch);
    otap_batch
        .set(payload_type, new_batch)
        .map_err(|_| ValueEditError::RewriteFailed)?;
    Ok(old_str)
}

/// Return `batch` with column `index` replaced by `column`, updating the
/// field's data type and keeping all field and schema metadata.
fn replace_column(
    batch: &RecordBatch,
    index: usize,
    column: ArrayRef,
) -> Result<RecordBatch, ValueEditError> {
    let schema = batch.schema();
    let mut fields: Vec<Arc<Field>> = schema.fields().iter().cloned().collect();
    fields[index] = Arc::new(
        fields[index]
            .as_ref()
            .clone()
            .with_data_type(column.data_type().clone()),
    );
    let mut columns = batch.columns().to_vec();
    columns[index] = column;
    RecordBatch::try_new(
        Arc::new(Schema::new_with_metadata(fields, schema.metadata().clone())),
        columns,
    )
    .map_err(|_| ValueEditError::RewriteFailed)
}

fn rebuild_strings(
    strings: &StringArrayAccessor<'_>,
    len: usize,
    edited: &EditedColumn<'_>,
) -> Result<ArrayRef, ValueEditError> {
    let EditedColumn {
        values,
        edits,
        replacement_text,
    } = *edited;
    let mut builder = StringBuilder::with_capacity(len, 0);
    let mut scratch = String::new();
    let mut next_edit = 0;
    for row in 0..len {
        let Some(text) = strings.str_at(row) else {
            builder.append_null();
            continue;
        };
        let first_edit = next_edit;
        while next_edit < edits.len() && values[edits[next_edit].value].row == row {
            next_edit += 1;
        }
        if first_edit == next_edit {
            builder.append_value(text);
            continue;
        }
        scratch.clear();
        let mut position = 0;
        for edit in &edits[first_edit..next_edit] {
            let unchanged = text
                .get(position..edit.start)
                .ok_or(ValueEditError::RewriteFailed)?;
            scratch.push_str(unchanged);
            match &edit.replacement {
                StagedReplacement::Mask(mask) => {
                    scratch.extend(std::iter::repeat_n(*mask, edit.end - edit.start));
                }
                StagedReplacement::Text { start, end } => scratch.push_str(
                    replacement_text
                        .get(*start as usize..*end as usize)
                        .ok_or(ValueEditError::RewriteFailed)?,
                ),
            }
            position = edit.end;
        }
        scratch.push_str(text.get(position..).ok_or(ValueEditError::RewriteFailed)?);
        builder.append_value(&scratch);
    }
    if next_edit != edits.len() {
        return Err(ValueEditError::RewriteFailed);
    }
    Ok(Arc::new(builder.finish()))
}

fn string_value_ranges(data: &ArrayData, out: &mut Vec<Range<usize>>) {
    match data.data_type() {
        DataType::Utf8 | DataType::LargeUtf8 => {
            if let Some(values) = data.buffers().get(1) {
                push_buffer_range(values, out);
            }
        }
        DataType::Dictionary(_, _) => {
            for child in data.child_data() {
                string_value_ranges(child, out);
            }
        }
        _ => {}
    }
}

fn push_buffer_range(buffer: &Buffer, out: &mut Vec<Range<usize>>) {
    if !buffer.is_empty() {
        let start = buffer.as_ptr() as usize;
        out.push(start..start + buffer.len());
    }
}

/// Whether any buffer reachable from any payload of `otap_batch` overlaps
/// one of the `sensitive` address ranges.
fn batch_overlaps(otap_batch: &OtapArrowRecords, sensitive: &[Range<usize>]) -> bool {
    if sensitive.is_empty() {
        return false;
    }
    otap_batch
        .allowed_payload_types()
        .iter()
        .filter_map(|payload_type| otap_batch.get(*payload_type))
        .flat_map(|batch| batch.columns().iter())
        .any(|column| array_overlaps(&column.to_data(), sensitive))
}

fn array_overlaps(data: &ArrayData, sensitive: &[Range<usize>]) -> bool {
    let mut ranges = Vec::new();
    for buffer in data.buffers() {
        push_buffer_range(buffer, &mut ranges);
    }
    if let Some(nulls) = data.nulls() {
        push_buffer_range(nulls.buffer(), &mut ranges);
    }
    ranges.iter().any(|range| {
        sensitive
            .iter()
            .any(|old| range.start < old.end && old.start < range.end)
    }) || data
        .child_data()
        .iter()
        .any(|child| array_overlaps(child, sensitive))
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{DictionaryArray, StringArray, UInt8Array, UInt16Array};
    use arrow::buffer::NullBuffer;
    use arrow::datatypes::UInt16Type;
    use otel_arrow_dfe_pdata::Consumer;
    use otel_arrow_dfe_pdata::Producer;
    use otel_arrow_dfe_pdata::otap::{Logs, Traces, from_record_messages};
    use otel_arrow_dfe_pdata::proto::OtlpProtoMessage;
    use otel_arrow_dfe_pdata::proto::opentelemetry::common::v1::{
        AnyValue, InstrumentationScope, KeyValue, any_value,
    };
    use otel_arrow_dfe_pdata::proto::opentelemetry::logs::v1::{
        LogRecord, LogsData, ResourceLogs, ScopeLogs,
    };
    use otel_arrow_dfe_pdata::proto::opentelemetry::resource::v1::Resource;
    use otel_arrow_dfe_pdata::testing::equiv::assert_equivalent;
    use otel_arrow_dfe_pdata::testing::round_trip::{encode_logs, otap_to_otlp};

    const STR: u8 = AttributeValueType::Str as u8;
    const INT: u8 = AttributeValueType::Int as u8;
    const SECRET: &str = "sekrit-value";
    const BODIES: &[ValueTarget] = &[ValueTarget::Body];

    /// One row of a test body column: `None` is a null body struct (stored
    /// with the empty type, since OTAP requires a non-null type column);
    /// otherwise the body type and the stored string (if any).
    type BodyRow<'a> = Option<(u8, Option<&'a str>)>;

    fn enabled() -> ValueAccess {
        ValueAccess::new(true)
    }

    fn strings(patterns: &[&str]) -> Vec<String> {
        patterns.iter().map(|p| (*p).to_string()).collect()
    }

    fn prefilter(access: &mut ValueAccess, patterns: &[&str]) -> ValuePrefilter {
        key_prefilter(access, patterns, &[])
    }

    fn key_prefilter(
        access: &mut ValueAccess,
        value_patterns: &[&str],
        key_patterns: &[&str],
    ) -> ValuePrefilter {
        access
            .compile(&strings(value_patterns), &strings(key_patterns))
            .expect("valid prefilter")
    }

    fn body_column(rows: &[BodyRow<'_>], dictionary: bool, extra_values: &[&str]) -> ArrayRef {
        let types: UInt8Array = rows
            .iter()
            .map(|row| Some(row.map_or(AttributeValueType::Empty as u8, |(ty, _)| ty)))
            .collect();
        let strings: Vec<Option<&str>> = rows.iter().map(|row| row.and_then(|(_, s)| s)).collect();
        let str_column: ArrayRef = if dictionary {
            let mut values: Vec<&str> = extra_values.to_vec();
            let keys: UInt16Array = strings
                .iter()
                .map(|value| {
                    value.map(|value| {
                        let index = values.iter().position(|v| *v == value).unwrap_or_else(|| {
                            values.push(value);
                            values.len() - 1
                        });
                        index as u16
                    })
                })
                .collect();
            Arc::new(
                DictionaryArray::<UInt16Type>::try_new(keys, Arc::new(StringArray::from(values)))
                    .expect("valid dictionary"),
            )
        } else {
            Arc::new(StringArray::from(strings))
        };
        let fields = Fields::from(vec![
            Field::new(consts::ATTRIBUTE_TYPE, DataType::UInt8, true),
            Field::new(consts::ATTRIBUTE_STR, str_column.data_type().clone(), true),
        ]);
        let nulls = NullBuffer::from(rows.iter().map(Option::is_some).collect::<Vec<_>>());
        Arc::new(
            StructArray::try_new(fields, vec![Arc::new(types), str_column], Some(nulls))
                .expect("valid body struct"),
        )
    }

    fn logs_batch(body: ArrayRef, severity: ArrayRef) -> OtapArrowRecords {
        let rows = body.len();
        let schema = Schema::new(vec![
            Field::new(consts::ID, DataType::UInt16, true),
            Field::new(consts::SEVERITY_TEXT, severity.data_type().clone(), true),
            Field::new(consts::BODY, body.data_type().clone(), true),
        ]);
        let ids: UInt16Array = (0..rows).map(|row| u16::try_from(row).ok()).collect();
        let batch = RecordBatch::try_new(Arc::new(schema), vec![Arc::new(ids), severity, body])
            .expect("valid logs batch");
        let mut records = OtapArrowRecords::Logs(Logs::default());
        records
            .set(ArrowPayloadType::Logs, batch)
            .expect("valid OTAP logs batch");
        records
    }

    fn logs_with_bodies(rows: &[BodyRow<'_>], dictionary: bool) -> OtapArrowRecords {
        let severity: ArrayRef = Arc::new(StringArray::from(vec![Some("INFO"); rows.len()]));
        logs_batch(body_column(rows, dictionary, &[]), severity)
    }

    fn string_bodies(texts: &[&str]) -> OtapArrowRecords {
        let rows: Vec<BodyRow<'_>> = texts.iter().map(|text| Some((STR, Some(*text)))).collect();
        logs_with_bodies(&rows, false)
    }

    fn body_struct(otap_batch: &OtapArrowRecords) -> &StructArray {
        otap_batch
            .root_record_batch()
            .and_then(|root| root.column_by_name(consts::BODY))
            .expect("body column")
            .as_struct()
    }

    fn body_values(otap_batch: &OtapArrowRecords) -> Vec<Option<String>> {
        let body = body_struct(otap_batch);
        let strings = StringArrayAccessor::try_new(
            body.column_by_name(consts::ATTRIBUTE_STR)
                .expect("str column"),
        )
        .expect("string column");
        (0..body.len())
            .map(|row| strings.str_at(row).map(str::to_owned))
            .collect()
    }

    fn select_all(
        access: &mut ValueAccess,
        otap_batch: OtapArrowRecords,
    ) -> (ValueSelection, Vec<SelectedValue>) {
        let all = prefilter(access, &["(?s)."]);
        access
            .select(otap_batch, &all, &TARGETS)
            .expect("selection succeeds")
    }

    fn mask(id: u64, start: u32, end: u32) -> ValueEdit {
        ValueEdit {
            id,
            start,
            end,
            replacement: Replacement::Mask(b'*'),
        }
    }

    fn text(id: u64, start: u32, end: u32, replacement: &str) -> ValueEdit {
        ValueEdit {
            id,
            start,
            end,
            replacement: Replacement::Text(replacement.to_string()),
        }
    }

    fn violation(selection: &mut ValueSelection, edits: Vec<ValueEdit>) -> String {
        match selection.add_edits(edits) {
            Err(ContractViolation(message)) => message,
            Ok(result) => panic!("expected a contract violation, got {result:?}"),
        }
    }

    fn string_value(text: &str) -> Option<AnyValue> {
        Some(AnyValue {
            value: Some(any_value::Value::StringValue(text.to_string())),
        })
    }

    fn attr(key: &str, text: &str) -> KeyValue {
        KeyValue {
            key: key.to_string(),
            value: string_value(text),
        }
    }

    fn int_attr(key: &str, value: i64) -> KeyValue {
        KeyValue {
            key: key.to_string(),
            value: Some(AnyValue {
                value: Some(any_value::Value::IntValue(value)),
            }),
        }
    }

    fn record(body: &str, attributes: Vec<KeyValue>) -> LogRecord {
        LogRecord {
            body: string_value(body),
            attributes,
            ..Default::default()
        }
    }

    /// One resource with one scope holding `records`.
    fn logs_data(
        resource_attributes: Vec<KeyValue>,
        scope_attributes: Vec<KeyValue>,
        records: Vec<LogRecord>,
    ) -> LogsData {
        LogsData {
            resource_logs: vec![ResourceLogs {
                resource: Some(Resource {
                    attributes: resource_attributes,
                    ..Default::default()
                }),
                scope_logs: vec![ScopeLogs {
                    scope: Some(InstrumentationScope {
                        name: "scope".to_string(),
                        attributes: scope_attributes,
                        ..Default::default()
                    }),
                    log_records: records,
                    ..Default::default()
                }],
                ..Default::default()
            }],
        }
    }

    fn decode(otap_batch: &OtapArrowRecords) -> LogsData {
        let OtlpProtoMessage::Logs(logs) = otap_to_otlp(otap_batch) else {
            panic!("expected logs");
        };
        logs
    }

    /// Every visible string stored in any payload, including dictionary
    /// values that no row references.
    fn stored_strings(otap_batch: &OtapArrowRecords) -> Vec<String> {
        fn collect(array: &dyn Array, out: &mut Vec<String>) {
            match array.data_type() {
                DataType::Utf8 => {
                    out.extend(array.as_string::<i32>().iter().flatten().map(str::to_owned));
                }
                DataType::Dictionary(_, _) => {
                    collect(array.as_any_dictionary().values().as_ref(), out);
                }
                DataType::Struct(_) => {
                    for child in array.as_struct().columns() {
                        collect(child.as_ref(), out);
                    }
                }
                _ => {}
            }
        }
        let mut out = Vec::new();
        for payload_type in otap_batch.allowed_payload_types() {
            if let Some(batch) = otap_batch.get(*payload_type) {
                for column in batch.columns() {
                    collect(column.as_ref(), &mut out);
                }
            }
        }
        out
    }

    /// Mask the whole text of every selected value containing `SECRET`.
    fn mask_secrets(selected: &[SelectedValue]) -> Vec<ValueEdit> {
        selected
            .iter()
            .filter_map(|value| {
                let start = value.text.find(SECRET)?;
                Some(mask(value.id, start as u32, (start + SECRET.len()) as u32))
            })
            .collect()
    }

    /// Scenario: A guest compiles a prefilter without the operator grant.
    /// Guarantees: Compilation returns `access-disabled` and no prefilter.
    #[test]
    fn compile_requires_operator_access() {
        let mut access = ValueAccess::new(false);
        assert!(matches!(
            access.compile(&strings(&["x"]), &[]),
            Err(PrefilterError::AccessDisabled)
        ));
    }

    /// Scenario: Combined pattern count, length, syntax, or program size is invalid.
    /// Guarantees: Each failure returns its specific prefilter error.
    #[test]
    fn compile_rejects_invalid_and_oversized_prefilters() {
        let mut access = enabled();
        let too_many = vec!["x".to_string(); MAX_PREFILTER_PATTERNS + 1];
        assert!(matches!(
            access.compile(&too_many, &[]),
            Err(PrefilterError::LimitExceeded)
        ));
        access.begin_guest_call();
        let too_long = vec!["x".repeat(MAX_PREFILTER_PATTERN_LEN + 1)];
        assert!(matches!(
            access.compile(&too_long, &[]),
            Err(PrefilterError::LimitExceeded)
        ));
        assert!(matches!(
            access.compile(&strings(&["(unclosed"]), &[]),
            Err(PrefilterError::InvalidSyntax)
        ));
        assert!(matches!(
            access.compile(&[r"\w{1000}\w{1000}".to_string()], &[]),
            Err(PrefilterError::TooComplex)
        ));

        access.begin_guest_call();
        let half = vec!["x".to_string(); MAX_PREFILTER_PATTERNS / 2 + 1];
        assert!(matches!(
            access.compile(&half, &half),
            Err(PrefilterError::LimitExceeded)
        ));
        assert!(matches!(
            access.compile(&[], &too_long),
            Err(PrefilterError::LimitExceeded)
        ));
        assert!(matches!(
            access.compile(&[], &strings(&["(unclosed"])),
            Err(PrefilterError::InvalidSyntax)
        ));
    }

    /// Scenario: A guest compiles prefilters repeatedly within one guest call
    /// and keeps several alive across calls.
    /// Guarantees: At most four compilations run per guest call and at most
    /// four prefilters are live per instance; dropping one or starting a new
    /// guest call restores only the corresponding allowance.
    #[test]
    fn compile_limits_live_and_per_call_prefilters() {
        let mut access = enabled();
        let live: Vec<ValuePrefilter> = (0..MAX_LIVE_PREFILTERS)
            .map(|_| prefilter(&mut access, &["x"]))
            .collect();
        access.begin_guest_call();
        assert!(matches!(
            access.compile(&strings(&["x"]), &[]),
            Err(PrefilterError::LimitExceeded)
        ));
        drop(live);
        for _ in 0..MAX_LIVE_PREFILTERS {
            access.prefilter_dropped();
        }

        for _ in 0..MAX_PREFILTER_COMPILES_PER_GUEST_CALL {
            let _ = prefilter(&mut access, &["x"]);
            access.prefilter_dropped();
        }
        assert!(matches!(
            access.compile(&strings(&["x"]), &[]),
            Err(PrefilterError::LimitExceeded)
        ));
        access.begin_guest_call();
        assert!(access.compile(&strings(&["x"]), &[]).is_ok());
    }

    /// Scenario: A batch mixes matching and non-matching string bodies with
    /// empty, null, non-string, and null-struct bodies, in plain and
    /// dictionary encodings.
    /// Guarantees: Only non-empty string bodies matched by the prefilter are
    /// disclosed, complete and in row order, with consecutive fresh IDs.
    #[test]
    fn select_discloses_only_matching_string_bodies() {
        for dictionary in [false, true] {
            let mut access = enabled();
            let digits = prefilter(&mut access, &["[0-9]"]);
            let rows = [
                Some((STR, Some("alpha 123"))),
                Some((STR, Some("beta"))),
                Some((STR, Some(""))),
                Some((STR, None)),
                Some((INT, None)),
                Some((INT, Some("stale 999"))),
                None,
                Some((STR, Some("gamma 456"))),
                Some((STR, Some("alpha 123"))),
            ];
            let (_, selected) = access
                .select(logs_with_bodies(&rows, dictionary), &digits, BODIES)
                .expect("selection succeeds");
            let texts: Vec<&str> = selected.iter().map(|body| body.text.as_str()).collect();
            assert_eq!(texts, ["alpha 123", "gamma 456", "alpha 123"]);
            let ids: Vec<u64> = selected.iter().map(|body| body.id).collect();
            assert_eq!(ids, [0, 1, 2], "dictionary={dictionary}");
        }
    }

    /// Scenario: The host is given a non-log batch, a log batch without a
    /// body column, and a log batch whose bodies have no string column.
    /// Guarantees: Non-log batches return `UnsupportedSignal` and are
    /// consumed; unsupported log payloads yield an empty selection and pass
    /// through unchanged; edits to an empty selection are rejected.
    #[test]
    fn select_rejects_non_log_batches_and_ignores_unsupported_log_payloads() {
        let mut access = enabled();
        let all = prefilter(&mut access, &["(?s)."]);

        let schema = Schema::new(vec![Field::new(consts::ID, DataType::UInt16, true)]);
        let batch = RecordBatch::try_new(
            Arc::new(schema),
            vec![Arc::new(UInt16Array::from(vec![Some(0_u16)]))],
        )
        .expect("valid batch");
        let mut without_body = OtapArrowRecords::Logs(Logs::default());
        without_body
            .set(ArrowPayloadType::Logs, batch)
            .expect("valid logs batch");

        let int_body = StructArray::try_new(
            Fields::from(vec![Field::new(
                consts::ATTRIBUTE_TYPE,
                DataType::UInt8,
                true,
            )]),
            vec![Arc::new(UInt8Array::from(vec![INT]))],
            None,
        )
        .expect("valid body struct");
        let severity: ArrayRef = Arc::new(StringArray::from(vec![Some("INFO")]));
        let without_strings = logs_batch(Arc::new(int_body), severity);

        let traces = OtapArrowRecords::Traces(Traces::default());
        assert!(matches!(
            access.select(traces, &all, &TARGETS),
            Err(ValueEditError::UnsupportedSignal)
        ));

        for records in [without_body, without_strings] {
            let (mut selection, selected) = access
                .select(records.clone(), &all, &TARGETS)
                .expect("selection succeeds");
            assert!(selected.is_empty());
            assert!(matches!(selection.add_edits(Vec::new()), Ok(Ok(()))));
            assert_eq!(selection.apply().expect("no edits"), records);

            let (mut selection, _) = access
                .select(records, &all, &TARGETS)
                .expect("selection succeeds");
            let message = violation(&mut selection, vec![mask(0, 0, 1)]);
            assert!(message.contains("unknown"), "{message}");
        }
    }

    /// Scenario: A guest replays a value ID from an earlier selection, or invents
    /// one, while editing a later selection.
    /// Guarantees: IDs are never reused across selections, and stale or unknown
    /// IDs are contract violations rather than edits to another value.
    #[test]
    fn stale_and_unknown_value_ids_are_rejected() {
        let mut access = enabled();
        let (first, first_bodies) = select_all(&mut access, string_bodies(&["one", "two"]));
        drop(first);
        let (mut second, second_bodies) = select_all(&mut access, string_bodies(&["one", "two"]));
        assert!(second_bodies[0].id > first_bodies[1].id);

        let message = violation(&mut second, vec![mask(first_bodies[0].id, 0, 1)]);
        assert!(message.contains("stale"), "{message}");
        let message = violation(&mut second, vec![mask(second_bodies[1].id + 1, 0, 1)]);
        assert!(message.contains("unknown"), "{message}");
    }

    /// Scenario: A guest stages edits with invalid ranges, ordering, overlap
    /// (within one call and across calls), or mask bytes.
    /// Guarantees: Each is a contract violation, and no violation message
    /// echoes body text.
    #[test]
    fn invalid_edits_are_contract_violations() {
        let body = format!("caf\u{e9} {SECRET}");
        let cases: Vec<(&str, Vec<Vec<ValueEdit>>)> = vec![
            ("unsorted ids", vec![vec![mask(1, 0, 1), mask(0, 0, 1)]]),
            ("overlap", vec![vec![mask(0, 0, 3), mask(0, 2, 4)]]),
            ("unsorted starts", vec![vec![mask(0, 4, 5), mask(0, 0, 1)]]),
            (
                "overlap across calls",
                vec![vec![mask(0, 0, 3)], vec![mask(0, 2, 4)]],
            ),
            ("empty", vec![vec![mask(0, 1, 1)]]),
            ("inverted", vec![vec![mask(0, 2, 1)]]),
            (
                "out of bounds",
                vec![vec![mask(0, 0, body.len() as u32 + 1)]],
            ),
            ("inside a character", vec![vec![mask(0, 0, 4)]]),
            (
                "control mask",
                vec![vec![ValueEdit {
                    replacement: Replacement::Mask(0x1f),
                    ..mask(0, 0, 1)
                }]],
            ),
            (
                "non-ASCII mask",
                vec![vec![ValueEdit {
                    replacement: Replacement::Mask(0x7f),
                    ..mask(0, 0, 1)
                }]],
            ),
        ];
        for (case, calls) in cases {
            let mut access = enabled();
            let (mut selection, _) = select_all(&mut access, string_bodies(&[&body, "other"]));
            let (last, earlier) = calls.split_last().expect("at least one call");
            for edits in earlier {
                assert!(
                    matches!(selection.add_edits(edits.clone()), Ok(Ok(()))),
                    "{case}"
                );
            }
            let message = violation(&mut selection, last.clone());
            assert!(!message.contains(SECRET), "{case}: {message}");
        }
    }

    /// Scenario: Edits exceed the per-selection edit-count or replacement-text
    /// limits.
    /// Guarantees: The selection fails closed: the batch is released immediately,
    /// later staging returns the same error, and apply returns no batch.
    #[test]
    fn edit_limits_fail_the_selection_and_release_the_batch() {
        let long_body = "x".repeat(MAX_EDITS_PER_SELECTION + 1);
        let oversized_text = "y".repeat(MAX_REPLACEMENT_TEXT_BYTES_PER_SELECTION + 1);
        let cases: Vec<(&str, Vec<ValueEdit>)> = vec![
            (
                "edit count",
                (0..=MAX_EDITS_PER_SELECTION as u32)
                    .map(|start| mask(0, start, start + 1))
                    .collect(),
            ),
            ("replacement text", vec![text(0, 0, 1, &oversized_text)]),
        ];
        for (case, edits) in cases {
            let mut access = enabled();
            let body = body_column(&[Some((STR, Some(long_body.as_str())))], false, &[]);
            let severity: ArrayRef = Arc::new(StringArray::from(vec![Some("INFO")]));
            let (mut selection, _) =
                select_all(&mut access, logs_batch(Arc::clone(&body), severity));
            assert_eq!(
                Arc::strong_count(&body),
                2,
                "{case}: selection holds the batch"
            );

            assert!(
                matches!(
                    selection.add_edits(edits),
                    Ok(Err(ValueEditError::LimitExceeded))
                ),
                "{case}"
            );
            assert_eq!(Arc::strong_count(&body), 1, "{case}: batch released");
            assert!(matches!(
                selection.add_edits(vec![mask(0, 0, 1)]),
                Ok(Err(ValueEditError::LimitExceeded))
            ));
            assert!(matches!(
                selection.apply(),
                Err(ValueEditError::LimitExceeded)
            ));
        }
    }

    /// Scenario: Selection exceeds the per-guest-call body count, selected
    /// bytes, or examined bytes, including across two selections in one call.
    /// Guarantees: Each returns `limit-exceeded`, and starting a new guest
    /// call restores the budget.
    #[test]
    fn select_enforces_per_call_limits() {
        let many = vec!["x"; MAX_SELECTED_VALUES_PER_GUEST_CALL + 1];
        let large = "x".repeat(MAX_SELECTED_VALUE_BYTES_PER_GUEST_CALL + 1);
        let half_examined = "x".repeat(MAX_EXAMINED_VALUE_BYTES_PER_GUEST_CALL / 2 + 1);

        let mut access = enabled();
        let all = prefilter(&mut access, &["(?s)."]);
        let digits = prefilter(&mut access, &["[0-9]"]);
        assert!(matches!(
            access.select(string_bodies(&many), &all, BODIES),
            Err(ValueEditError::LimitExceeded)
        ));
        access.begin_guest_call();
        assert!(matches!(
            access.select(string_bodies(&[&large]), &all, BODIES),
            Err(ValueEditError::LimitExceeded)
        ));
        access.begin_guest_call();
        let (_, selected) = access
            .select(string_bodies(&[&half_examined]), &digits, BODIES)
            .expect("first examination fits");
        assert!(selected.is_empty());
        assert!(matches!(
            access.select(string_bodies(&[&half_examined]), &digits, BODIES),
            Err(ValueEditError::LimitExceeded)
        ));
        access.begin_guest_call();
        assert!(access.select(string_bodies(&["x"]), &all, BODIES).is_ok());
    }

    /// Scenario: A mostly null body column exceeds the row budget, then two
    /// smaller selections use it up in a new guest call.
    /// Guarantees: Null and empty rows count toward the shared cap, exactly
    /// the cap is accepted, and a new guest call restores the budget.
    #[test]
    fn select_counts_null_and_empty_rows_against_guest_call_budget() {
        let mut access = enabled();
        let all = prefilter(&mut access, &["(?s)."]);
        let mut rows = vec![None; MAX_EXAMINED_ROWS_PER_GUEST_CALL + 1];
        rows[0] = Some((STR, Some("x")));
        rows[1] = Some((STR, Some("")));
        assert!(matches!(
            access.select(logs_with_bodies(&rows, false), &all, BODIES),
            Err(ValueEditError::LimitExceeded)
        ));

        access.begin_guest_call();
        let half = logs_with_bodies(&rows[..MAX_EXAMINED_ROWS_PER_GUEST_CALL / 2], false);
        for _ in 0..2 {
            let (_, selected) = access
                .select(half.clone(), &all, BODIES)
                .expect("half the row budget fits");
            assert_eq!(selected.len(), 1);
        }
        assert!(matches!(
            access.select(string_bodies(&[""]), &all, BODIES),
            Err(ValueEditError::LimitExceeded)
        ));
    }

    /// Scenario: A selection is applied without any staged edits.
    /// Guarantees: The original batch is returned without rebuilding any
    /// column.
    #[test]
    fn apply_without_edits_returns_the_original_batch() {
        let mut access = enabled();
        let records = string_bodies(&["unchanged"]);
        let original = records.clone();
        let (selection, _) = select_all(&mut access, records);
        let output = selection.apply().expect("no edits");
        let before = original.root_record_batch().expect("root");
        let after = output.root_record_batch().expect("root");
        for (before, after) in before.columns().iter().zip(after.columns()) {
            assert!(Arc::ptr_eq(before, after));
        }
    }

    /// Scenario: Several edits are applied: masks (including over multibyte
    /// text), text replacement, deletion, adjacent ranges, multiple edits per
    /// body, and rows that are unselected, unedited, null, or non-string.
    /// Guarantees: Only the requested byte ranges change, every other row and
    /// column is preserved, and unrelated columns keep their buffers.
    #[test]
    fn apply_rewrites_only_requested_ranges() {
        let mut access = enabled();
        let rows = [
            Some((STR, Some("card 1234 and 5678 end"))),
            Some((STR, Some("caf\u{e9} 42"))),
            Some((STR, Some("abcdef"))),
            Some((STR, Some("untouched"))),
            Some((INT, None)),
            None,
            Some((STR, Some("no digits"))),
        ];
        let records = logs_with_bodies(&rows, false);
        let severity = Arc::clone(
            records
                .root_record_batch()
                .expect("root")
                .column_by_name(consts::SEVERITY_TEXT)
                .expect("severity"),
        );
        let digits = prefilter(&mut access, &["[0-9]|abc|untouched"]);
        let (mut selection, selected) = access.select(records, &digits, BODIES).expect("selection");
        let ids: Vec<u64> = selected.iter().map(|body| body.id).collect();
        assert_eq!(selected.len(), 4);

        let edits = vec![
            mask(ids[0], 5, 9),
            text(ids[0], 14, 18, "[x]"),
            text(ids[0], 18, 22, ""),
            mask(ids[1], 0, 5),
            mask(ids[2], 0, 2),
            text(ids[2], 2, 4, "--"),
        ];
        assert!(matches!(selection.add_edits(edits), Ok(Ok(()))));
        let output = selection.apply().expect("rewrite succeeds");

        assert_eq!(
            body_values(&output),
            vec![
                Some("card **** and [x]".to_string()),
                Some("***** 42".to_string()),
                Some("**--ef".to_string()),
                Some("untouched".to_string()),
                None,
                None,
                Some("no digits".to_string()),
            ]
        );
        let root = output.root_record_batch().expect("root");
        assert!(Arc::ptr_eq(
            &severity,
            root.column_by_name(consts::SEVERITY_TEXT)
                .expect("severity")
        ));
        let body = body_struct(&output);
        let types = body
            .column_by_name(consts::ATTRIBUTE_TYPE)
            .expect("type")
            .as_primitive::<UInt8Type>();
        assert_eq!(
            (0..body.len())
                .map(|row| body.is_valid(row).then(|| types.value(row)))
                .collect::<Vec<_>>(),
            vec![
                Some(STR),
                Some(STR),
                Some(STR),
                Some(STR),
                Some(INT),
                None,
                Some(STR)
            ]
        );
    }

    /// Scenario: An edit targets a dictionary with an unreferenced entry.
    /// Guarantees: Output stays dictionary-encoded without either discarded value.
    #[test]
    fn apply_rebuilds_dictionary_without_removed_values() {
        let mut access = enabled();
        let secret_body = format!("token {SECRET}");
        let rows = [
            Some((STR, Some(secret_body.as_str()))),
            Some((STR, Some("plain"))),
        ];
        let unreferenced = format!("orphan {SECRET}");
        let severity: ArrayRef = Arc::new(StringArray::from(vec![Some("INFO"); 2]));
        let records = logs_batch(body_column(&rows, true, &[&unreferenced]), severity);
        let (mut selection, selected) = select_all(&mut access, records);
        assert!(matches!(
            selection.add_edits(vec![text(
                selected[0].id,
                6,
                secret_body.len() as u32,
                "[removed]"
            )]),
            Ok(Ok(()))
        ));
        let output = selection.apply().expect("rewrite succeeds");

        let body = body_struct(&output);
        let column = body.column_by_name(consts::ATTRIBUTE_STR).expect("str");
        assert_eq!(
            column.data_type(),
            &DataType::Dictionary(Box::new(DataType::UInt16), Box::new(DataType::Utf8))
        );
        let values = column
            .as_any_dictionary()
            .values()
            .as_string::<i32>()
            .iter()
            .flatten()
            .map(str::to_owned)
            .collect::<Vec<_>>();
        assert!(
            values.iter().all(|value| !value.contains(SECRET)),
            "{values:?}"
        );
        assert_eq!(
            body_values(&output),
            vec![
                Some("token [removed]".to_string()),
                Some("plain".to_string())
            ]
        );
    }

    /// Scenario: Another column of the batch shares the original body string
    /// buffer, so rewriting the body alone would leave the removed text in
    /// the output.
    /// Guarantees: Apply fails with `rewrite-failed` and returns no batch.
    #[test]
    fn apply_rejects_output_that_retains_original_body_bytes() {
        let mut access = enabled();
        let rows = [Some((STR, Some(SECRET)))];
        let body = body_column(&rows, false, &[]);
        let shared = Arc::clone(body.as_struct().column(1));
        let (mut selection, selected) = select_all(&mut access, logs_batch(body, shared));
        assert!(matches!(
            selection.add_edits(vec![mask(selected[0].id, 0, 4)]),
            Ok(Ok(()))
        ));
        assert!(matches!(
            selection.apply(),
            Err(ValueEditError::RewriteFailed)
        ));
    }

    /// Scenario: The body string values and another column are disjoint
    /// slices of one allocation, as when several columns are decoded from a
    /// single Arrow IPC message body.
    /// Guarantees: The overlap check compares visible byte ranges, so the
    /// rewrite succeeds and the neighboring column is preserved.
    #[test]
    fn apply_accepts_disjoint_slices_of_a_shared_allocation() {
        use arrow::buffer::OffsetBuffer;

        let shared = Buffer::from(format!("{SECRET}INFO").into_bytes());
        let secret_len = SECRET.len();
        let body_strings = StringArray::new(
            OffsetBuffer::from_lengths([secret_len]),
            shared.slice_with_length(0, secret_len),
            None,
        );
        let severity = StringArray::new(
            OffsetBuffer::from_lengths([4]),
            shared.slice_with_length(secret_len, 4),
            None,
        );
        assert_eq!(
            body_strings.values().data_ptr(),
            severity.values().data_ptr(),
            "both columns must share one allocation"
        );
        let fields = Fields::from(vec![
            Field::new(consts::ATTRIBUTE_TYPE, DataType::UInt8, true),
            Field::new(consts::ATTRIBUTE_STR, DataType::Utf8, true),
        ]);
        let body: ArrayRef = Arc::new(
            StructArray::try_new(
                fields,
                vec![
                    Arc::new(UInt8Array::from(vec![STR])),
                    Arc::new(body_strings),
                ],
                None,
            )
            .expect("valid body struct"),
        );
        let severity: ArrayRef = Arc::new(severity);

        let mut access = enabled();
        let (mut selection, selected) =
            select_all(&mut access, logs_batch(body, Arc::clone(&severity)));
        assert!(matches!(
            selection.add_edits(vec![mask(selected[0].id, 0, secret_len as u32)]),
            Ok(Ok(()))
        ));
        let output = selection.apply().expect("disjoint slices are not overlaps");
        assert_eq!(body_values(&output), vec![Some("*".repeat(secret_len))]);
        let root = output.root_record_batch().expect("root");
        assert!(Arc::ptr_eq(
            &severity,
            root.column_by_name(consts::SEVERITY_TEXT)
                .expect("severity")
        ));
    }

    /// Scenario: A logs batch carries string and non-string values in record
    /// bodies and in record, scope, and resource attributes; the guest
    /// selects every target, then only resource attributes and bodies,
    /// listed out of order and repeated.
    /// Guarantees: Every non-empty string value of each requested target is
    /// disclosed with its key (none for bodies), grouped in `value-target`
    /// declaration order with consecutive IDs; non-string and empty values
    /// and unrequested targets are never disclosed.
    #[test]
    fn select_returns_requested_targets_in_declaration_order() {
        let data = logs_data(
            vec![attr("host", "res-1"), int_attr("pid", 7)],
            vec![attr("lib", "scope-1")],
            vec![
                record(
                    "body-1",
                    vec![
                        attr("user", "rec-1"),
                        int_attr("count", 3),
                        attr("empty", ""),
                    ],
                ),
                record("body-2", vec![attr("user", "rec-2")]),
            ],
        );
        let mut access = enabled();
        let all = prefilter(&mut access, &["(?s)."]);
        let (_, selected) = access
            .select(encode_logs(&data), &all, &TARGETS)
            .expect("selection succeeds");
        let summary: Vec<_> = selected
            .iter()
            .map(|value| {
                (
                    value.id,
                    value.target,
                    value.key.as_deref(),
                    value.text.as_str(),
                )
            })
            .collect();
        assert_eq!(
            summary,
            vec![
                (0, ValueTarget::Body, None, "body-1"),
                (1, ValueTarget::Body, None, "body-2"),
                (2, ValueTarget::RecordAttribute, Some("user"), "rec-1"),
                (3, ValueTarget::RecordAttribute, Some("user"), "rec-2"),
                (4, ValueTarget::ScopeAttribute, Some("lib"), "scope-1"),
                (5, ValueTarget::ResourceAttribute, Some("host"), "res-1"),
            ]
        );

        let some = [
            ValueTarget::ResourceAttribute,
            ValueTarget::Body,
            ValueTarget::ResourceAttribute,
        ];
        let (_, selected) = access
            .select(encode_logs(&data), &all, &some)
            .expect("selection succeeds");
        let summary: Vec<_> = selected
            .iter()
            .map(|value| (value.id, value.target, value.text.as_str()))
            .collect();
        assert_eq!(
            summary,
            vec![
                (6, ValueTarget::Body, "body-1"),
                (7, ValueTarget::Body, "body-2"),
                (8, ValueTarget::ResourceAttribute, "res-1"),
            ]
        );
    }

    /// Scenario: A prefilter has only a key pattern; the batch has record
    /// and resource attributes under matching keys, an attribute whose
    /// value (not key) matches the pattern, and a body whose text matches.
    /// Guarantees: Only the values stored under matching keys are disclosed:
    /// key patterns select attribute values by key and never select bodies.
    #[test]
    fn key_patterns_select_attribute_values_by_key() {
        let data = logs_data(
            vec![attr("db.password", "res-opaque")],
            vec![],
            vec![record(
                "password",
                vec![attr("Password", "rec-opaque"), attr("note", "password")],
            )],
        );
        let mut access = enabled();
        let by_key = key_prefilter(&mut access, &[], &["(?i)password$"]);
        let (_, selected) = access
            .select(encode_logs(&data), &by_key, &TARGETS)
            .expect("selection succeeds");
        let summary: Vec<_> = selected
            .iter()
            .map(|value| (value.target, value.key.as_deref(), value.text.as_str()))
            .collect();
        assert_eq!(
            summary,
            vec![
                (ValueTarget::RecordAttribute, Some("Password"), "rec-opaque"),
                (
                    ValueTarget::ResourceAttribute,
                    Some("db.password"),
                    "res-opaque"
                ),
            ]
        );
    }

    /// Scenario: A batch holds the same secret in a body and in record,
    /// scope, and resource string attributes, next to unrelated string and
    /// integer attributes; the guest masks the secret everywhere it was
    /// selected.
    /// Guarantees: Every edited value is rewritten, every other value and
    /// attribute is preserved, and no stored string in any payload still
    /// contains the secret.
    #[test]
    fn apply_rewrites_values_at_every_level() {
        let input = |secret: &str| {
            logs_data(
                vec![attr("host", &format!("h-{secret}")), int_attr("pid", 7)],
                vec![
                    attr("lib", &format!("{secret}-lib")),
                    attr("version", "1.0"),
                ],
                vec![
                    record(
                        &format!("body {secret}"),
                        vec![attr("user", &format!("u:{secret}")), int_attr("count", 3)],
                    ),
                    record("plain", vec![attr("user", "other")]),
                ],
            )
        };
        let mut access = enabled();
        let secret = prefilter(&mut access, &[SECRET]);
        let (mut selection, selected) = access
            .select(encode_logs(&input(SECRET)), &secret, &TARGETS)
            .expect("selection succeeds");
        let targets: Vec<ValueTarget> = selected.iter().map(|value| value.target).collect();
        assert_eq!(targets, TARGETS);
        assert!(matches!(
            selection.add_edits(mask_secrets(&selected)),
            Ok(Ok(()))
        ));
        let output = selection.apply().expect("rewrite succeeds");

        let masked = "*".repeat(SECRET.len());
        assert_equivalent(
            &[OtlpProtoMessage::Logs(input(&masked))],
            &[OtlpProtoMessage::Logs(decode(&output))],
        );
        let leaked: Vec<String> = stored_strings(&output)
            .into_iter()
            .filter(|value| value.contains(SECRET))
            .collect();
        assert!(leaked.is_empty(), "{leaked:?}");
    }

    /// Scenario: Edits start and end equality runs in transport-encoded attributes.
    /// Guarantees: Edited attributes keep their original parent records.
    #[test]
    fn attribute_edits_keep_parent_ids_under_transport_encoding() {
        let shared = "same-value";
        let data = logs_data(
            vec![],
            vec![],
            vec![
                record("r0", vec![]),
                record("r1", vec![attr("j", shared)]),
                record("r2", vec![attr("j", shared), attr("k", "4111111111111111")]),
                record("r3", vec![attr("j", shared), attr("k", "5500005555555559")]),
            ],
        );
        let mut records = encode_logs(&data);
        records
            .encode_transport_optimized()
            .expect("transport encoding");
        let attributes = records
            .get(ArrowPayloadType::LogAttrs)
            .expect("record attributes");
        let encoding = attributes
            .schema()
            .field_with_name(consts::PARENT_ID)
            .expect("parent_id")
            .metadata()
            .get(consts::metadata::COLUMN_ENCODING)
            .cloned();
        assert_eq!(
            encoding.as_deref(),
            Some(consts::metadata::encodings::QUASI_DELTA)
        );
        let encoded_ids: Vec<u16> = attributes
            .column_by_name(consts::PARENT_ID)
            .expect("parent_id")
            .as_primitive::<UInt16Type>()
            .values()
            .to_vec();
        assert_eq!(encoded_ids, [0, 1, 1, 1, 2], "fixture must stay ambiguous");

        let mut access = enabled();
        let all = prefilter(&mut access, &["(?s)."]);
        let (mut selection, selected) = access
            .select(records, &all, &[ValueTarget::RecordAttribute])
            .expect("selection succeeds");
        // Rows are sorted by key, value, then parent ID, so the last `j`
        // belongs to `r3`.
        let last_j = selected
            .iter()
            .rfind(|value| value.key.as_deref() == Some("j"))
            .expect("selected j");
        let mut edits = vec![mask(last_j.id, 0, shared.len() as u32)];
        edits.extend(
            selected
                .iter()
                .filter(|value| value.key.as_deref() == Some("k"))
                .map(|value| mask(value.id, 0, value.text.len() as u32)),
        );
        assert_eq!(edits.len(), 3);
        assert!(matches!(selection.add_edits(edits), Ok(Ok(()))));
        let output = selection.apply().expect("rewrite succeeds");

        let masked_k = "*".repeat(16);
        let expected = logs_data(
            vec![],
            vec![],
            vec![
                record("r0", vec![]),
                record("r1", vec![attr("j", shared)]),
                record("r2", vec![attr("j", shared), attr("k", &masked_k)]),
                record(
                    "r3",
                    vec![attr("j", &"*".repeat(shared.len())), attr("k", &masked_k)],
                ),
            ],
        );
        assert_equivalent(
            &[OtlpProtoMessage::Logs(expected)],
            &[OtlpProtoMessage::Logs(decode(&output))],
        );
    }

    /// Single-row attributes batch for `parent_id` 0 with key `k`.
    fn attributes_batch(str_column: ArrayRef) -> RecordBatch {
        let schema = Schema::new(vec![
            Field::new(consts::PARENT_ID, DataType::UInt16, false),
            Field::new(consts::ATTRIBUTE_KEY, DataType::Utf8, false),
            Field::new(consts::ATTRIBUTE_TYPE, DataType::UInt8, false),
            Field::new(consts::ATTRIBUTE_STR, DataType::Utf8, true),
        ]);
        RecordBatch::try_new(
            Arc::new(schema),
            vec![
                Arc::new(UInt16Array::from(vec![0_u16])),
                Arc::new(StringArray::from(vec!["k"])),
                Arc::new(UInt8Array::from(vec![STR])),
                str_column,
            ],
        )
        .expect("valid attributes batch")
    }

    /// Scenario: Record and scope attributes share one string buffer that
    /// holds a secret; the guest edits only the record attribute, then, on
    /// a second batch, both.
    /// Guarantees: Editing one payload while another still references the
    /// original bytes fails with `rewrite-failed`; editing every payload
    /// that holds the bytes succeeds.
    #[test]
    fn apply_rejects_attribute_output_that_retains_original_bytes() {
        let batch = || {
            let shared: ArrayRef = Arc::new(StringArray::from(vec![SECRET]));
            let mut records = string_bodies(&["body"]);
            records
                .set(
                    ArrowPayloadType::LogAttrs,
                    attributes_batch(Arc::clone(&shared)),
                )
                .expect("record attributes");
            records
                .set(ArrowPayloadType::ScopeAttrs, attributes_batch(shared))
                .expect("scope attributes");
            records
        };
        let mut access = enabled();
        let secret = prefilter(&mut access, &[SECRET]);

        let (mut selection, selected) = access
            .select(batch(), &secret, &[ValueTarget::RecordAttribute])
            .expect("selection succeeds");
        assert!(matches!(
            selection.add_edits(mask_secrets(&selected)),
            Ok(Ok(()))
        ));
        assert!(matches!(
            selection.apply(),
            Err(ValueEditError::RewriteFailed)
        ));

        let (mut selection, selected) = access
            .select(
                batch(),
                &secret,
                &[ValueTarget::RecordAttribute, ValueTarget::ScopeAttribute],
            )
            .expect("selection succeeds");
        assert_eq!(selected.len(), 2);
        assert!(matches!(
            selection.add_edits(mask_secrets(&selected)),
            Ok(Ok(()))
        ));
        let output = selection.apply().expect("every holder is rewritten");
        assert!(
            stored_strings(&output)
                .iter()
                .all(|value| !value.contains(SECRET))
        );
    }

    /// Scenario: Edit all target levels after an Arrow IPC round trip.
    /// Guarantees: Shared IPC storage does not cause false overlap failures;
    /// other values stay intact and removed text is absent from stored strings.
    #[test]
    fn apply_accepts_ipc_decoded_batches() {
        let input = |secret: &str| {
            logs_data(
                vec![attr("host", secret)],
                vec![attr("lib", &format!("{secret} lib"))],
                vec![
                    record(
                        &format!("a {secret}"),
                        vec![attr("note", secret), attr("other", "keep")],
                    ),
                    record("plain", vec![attr("note", "keep")]),
                ],
            )
        };
        let mut records = encode_logs(&input(SECRET));
        let mut bar = Producer::new()
            .produce_bar(&mut records)
            .expect("encode IPC");
        let messages = Consumer::default()
            .consume_bar(&mut bar)
            .expect("decode IPC");
        let decoded =
            OtapArrowRecords::Logs(from_record_messages::<Logs>(messages).expect("decoded logs"));

        let mut access = enabled();
        let secret = prefilter(&mut access, &[SECRET]);
        let (mut selection, selected) = access
            .select(decoded, &secret, &TARGETS)
            .expect("selection succeeds");
        assert_eq!(selected.len(), 4);
        assert!(matches!(
            selection.add_edits(mask_secrets(&selected)),
            Ok(Ok(()))
        ));
        let output = selection.apply().expect("IPC-decoded batch rewrites");

        assert_equivalent(
            &[OtlpProtoMessage::Logs(input(&"*".repeat(SECRET.len())))],
            &[OtlpProtoMessage::Logs(decode(&output))],
        );
        assert!(
            stored_strings(&output)
                .iter()
                .all(|value| !value.contains(SECRET))
        );
    }
}
