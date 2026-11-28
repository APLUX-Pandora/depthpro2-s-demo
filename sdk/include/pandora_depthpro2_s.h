#ifndef PANDORA_DEPTHPRO2_S_H
#define PANDORA_DEPTHPRO2_S_H

#include <stddef.h>
#include <stdint.h>
#include "pandora_runtime.h"

#ifdef __cplusplus
extern "C" {
#endif

#define PDP2_API __attribute__((visibility("default")))
#define PDP2_VERSION "1.1.0"
#define PDP2_MAX_BATCH_SIZE 16u

typedef struct pdp2_model pdp2_model_t;

typedef struct pdp2_batch_item {
    const uint8_t *rgb;
    size_t rgb_bytes;
    uint32_t width;
    uint32_t height;
    double f_px;
    float *inverse_depth;
    float *depth;
    size_t output_elements;
} pdp2_batch_item_t;

/*
 * Native model execution timing in milliseconds from the most recent successful
 * pdp2_infer() or pdp2_infer_batch() call on a model handle.
 * Measures QNN graphExecute() only; excludes image decoding, resizing,
 * normalization, and metric-depth post-processing.
 */
typedef struct pdp2_timing {
    double total_inference_ms;
    size_t item_count;
    double item_inference_ms[PDP2_MAX_BATCH_SIZE];
    double group_inference_ms[PDP2_MAX_BATCH_SIZE];
} pdp2_timing_t;

enum {
    PDP2_OK = 0,
    PDP2_INVALID_ARGUMENT = -1,
    PDP2_MODEL_ERROR = -2,
    PDP2_BACKEND_ERROR = -3,
    PDP2_STATE_ERROR = -4,
    PDP2_INTERNAL_ERROR = -5
};

PDP2_API const char *pdp2_version(void);
PDP2_API const char *pdp2_last_error(void);

/* *out must be NULL. Model load is synchronous. NULL runtime uses model-owned defaults. */
PDP2_API int pdp2_open(const char *model_dir, const pandora_runtime_t *runtime,
                      pdp2_model_t **out);

/* Optional query for the graph dimensions selected for the upright source. */
PDP2_API int pdp2_input_size(const pdp2_model_t *model, uint32_t width, uint32_t height,
                            uint32_t *input_width, uint32_t *input_height);

/*
 * RGB is contiguous uint8 HWC at the upright source width and height.
 * rgb_bytes must equal 3 * width * height. The SDK resizes RGB as needed.
 * f_px is the focal length in pixels of the upright source (or 0 if unknown).
 * inverse_depth and, when f_px > 0, depth each have room for width * height floats.
 * depth must be NULL when f_px is 0. Buffers must not overlap and are borrowed
 * until return. Outputs are row-major at the source size and valid on success.
 * A zero inverse depth corresponds to positive infinite metric depth.
 */
PDP2_API int pdp2_infer(pdp2_model_t *model, const uint8_t *rgb, size_t rgb_bytes,
                       uint32_t width, uint32_t height, double f_px,
                       float *inverse_depth, float *depth, size_t output_elements);

/*
 * Infer a batch of 1..PDP2_MAX_BATCH_SIZE images.
 * Each item follows the same buffer and focal length rules as pdp2_infer().
 * Output buffers across items in the same batch must not overlap.
 * Images selecting the same static graph execute together via QNN HTP native
 * batch execution, and results are written to each item in the original order.
 */
PDP2_API int pdp2_infer_batch(pdp2_model_t *model, const pdp2_batch_item_t *items,
                              size_t count);

/*
 * Read native QNN graphExecute() timing from the last successful inference call
 * on this handle. Before the first successful inference, item_count is 0.
 */
PDP2_API int pdp2_last_timing(const pdp2_model_t *model, pdp2_timing_t *out);

/*
 * Serialize calls on each handle, including close. A handle belongs to its
 * opening process. Close consumes a same-process handle even if backend
 * teardown returns an error. NULL and *model == NULL are safe to close.
 */
PDP2_API int pdp2_close(pdp2_model_t **model);

#ifdef __cplusplus
}
#endif

#endif
