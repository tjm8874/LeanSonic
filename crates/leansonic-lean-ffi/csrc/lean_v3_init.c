#include <lean/lean.h>
#include <stdint.h>

extern void lean_initialize_runtime_module(void);
extern lean_object* initialize_leansonic_x2dspec_LeanSonic_Export_PlanFfi(uint8_t builtin);

/* Initialize the statically-linked Lean 4.36.0 runtime & LeanSonic.Export.PlanFfi module once. */
int32_t leansonic_v3_ffi_init(void) {
    static int initialized = 0;
    if (initialized) {
        return 0;
    }
    lean_initialize_runtime_module();
    lean_object* res = initialize_leansonic_x2dspec_LeanSonic_Export_PlanFfi(1 /* builtin */);
    if (lean_io_result_is_ok(res)) {
        lean_dec_ref(res);
        lean_io_mark_end_initialization();
        lean_init_task_manager();
        initialized = 1;
        return 0;
    } else {
        lean_io_result_show_error(res);
        lean_dec_ref(res);
        return -1;
    }
}
