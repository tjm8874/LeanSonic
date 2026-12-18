# Issue `#1197` — Lean 4 Guard Predicate Mutation Audit

- **Seed**: `0x119720261218`
- **Operators (fixed upfront)**: `cmp_flip`, `const_pm1`, `conj_drop`, `bool_op_swap`
- **Wall Time**: `1613.71 ms` (pure CPU, standalone `rustc -C opt-level=0`)
- **2-Run Byte-Identical + Planted-Fault Red Control**: PASS (`tools/audit_guard_mutations.py --self-test`)

## Absolute Counts by Guard Batch

| Group | Verified Guards | Mutants | Parity Killed | Equivalent / Pseudo-Verified | Parity Survivors | Effective Verified | Unit-Literal Guards | Unit Mutants | Unit Killed | Unit Survivors |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1115` (Qwen4MultiseqSsot1115 (multiseq / multiseq_verify)) | `19` | `162` | `146` | `16` | `0` | **`19`** | `5` | `45` | `21` | `24` |
| `1116` (Qwen4MtpSsot1116 (qwen4_mtp)) | `23` | `227` | `227` | `0` | `0` | **`23`** | `3` | `31` | `26` | `5` |
| `1129` (ServingBpePipelineSsot1129 (qwen_bpe / serving)) | `59` | `363` | `362` | `1` | `0` | **`59`** | `1` | `7` | `5` | `2` |
| **Total** | **`101`** | **`752`** | **`735`** | **`17`** | **`0`** | **`101`** | **`9`** | **`83`** | **`52`** | **`31`** |

## Equivalent / Unkilled Parity Mutant Details

- `1115` `ms_reusable_kv_buf_direct_ok_1115_ir` (`cmp_flip`: `>=->>@161`)
- `1115` `ms_reusable_kv_buf_direct_ok_1115_ir` (`const_pm1`: `0->1@126`)
- `1115` `ms_reusable_kv_buf_grow_ok_1115_ir` (`cmp_flip`: `>=->>@125`)
- `1115` `ms_reusable_kv_buf_grow_ok_1115_ir` (`const_pm1`: `0->1@90`)
- `1115` `ms_shared_prefix_full_replace_ok_1115_ir` (`cmp_flip`: `<-><=@107`)
- `1115` `ms_shared_prefix_full_replace_ok_1115_ir` (`cmp_flip`: `<-><=@155`)
- `1115` `ms_shared_prefix_full_replace_ok_1115_ir` (`const_pm1`: `64->65@110`)
- `1115` `ms_shared_prefix_full_replace_ok_1115_ir` (`const_pm1`: `64->65@157`)
- `1115` `ms_shared_prefix_full_replace_ok_1115_ir` (`const_pm1`: `0->1@202`)
- `1115` `ms_shared_prefix_is_attached_1115_ir` (`cmp_flip`: `<-><=@9`)
- `1115` `ms_shared_prefix_is_attached_1115_ir` (`cmp_flip`: `<-><=@51`)
- `1115` `ms_shared_prefix_is_attached_1115_ir` (`const_pm1`: `64->65@12`)
- `1115` `ms_shared_prefix_is_attached_1115_ir` (`const_pm1`: `64->65@53`)
- `1115` `ms_shared_prefix_is_attached_1115_ir` (`const_pm1`: `0->1@92`)
- `1115` `ms_verify_batch_shape_valid_1115_ir` (`const_pm1`: `256->257@153`)
- `1115` `ms_verify_batch_shape_valid_1115_ir` (`conj_drop`: `drop_rhs`)
- `1129` `script_guard_is_inline_toggle_1129_ir` (`const_pm1`: `0->1@107`)
