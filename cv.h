#ifndef CV_H_
#define CV_H_

#define CV_VERSION_MAJOR 0
#define CV_VERSION_MINOR 1
#define CV_VERSION_PATCH 0
#define CV_VERSION "0.1.0"

#include <stddef.h>
#include <stdint.h>

// ARM NEON detection
#if defined(__ARM_NEON) || defined(__ARM_NEON__) || defined(_M_ARM64)
#define CV_HAS_ARM_NEON
#include <arm_neon.h>
#endif

// x86 AVX2 detection
#if defined(__AVX2__)
#define CV_HAS_AVX2
#include <immintrin.h>
#endif

// Architecture indicator macro - shows which SIMD backend is active.
// Usage: printf("libcv using: %s\n", CV_ARCH);
#if defined(CV_HAS_ARM_NEON)
#define CV_ARCH "NEON"
#elif defined(CV_HAS_AVX2)
#define CV_ARCH "AVX2"
#else
#define CV_ARCH "SCALAR"
#endif

#ifndef CVDEF
#define CVDEF
#endif

#ifndef CV_ASSERT
#include <assert.h>
#define CV_ASSERT(x) assert(x)
#endif

// Allocators (override before including to customize).
#ifndef CV_MALLOC
#define CV_MALLOC(sz) malloc(sz)
#endif
#ifndef CV_FREE
#define CV_FREE(p) free(p)
#endif

// Aligned allocator for owned pixel buffers. aligned_alloc requires the size
// be a multiple of the alignment, which cv_image guarantees (height * stride,
// stride padded to CV_ALIGN). Both default allocators are released with free().
#ifndef CV_ALIGNED_ALLOC
#define CV_ALIGNED_ALLOC(align, sz) aligned_alloc((align), (sz))
#endif
#ifndef CV_ALIGNED_FREE
#define CV_ALIGNED_FREE(p) free(p)
#endif

// SIMD-friendly row alignment. Owned images align the base to CV_ALIGN and pad
// the stride to a CV_ALIGN multiple so every row starts aligned. Views and ROIs
// inherit the caller/parent stride and may be unaligned, so kernels must use
// unaligned loads and treat alignment only as a fast path.
#ifndef CV_ALIGN
#define CV_ALIGN 32
#endif
#define CV_ALIGN_UP(n, a) (((size_t)(n) + ((size_t)(a) - 1)) & ~((size_t)(a) - 1))

/* Core types */

typedef enum {
  CV_U8,
  CV_F32,
} CvDtype;

// Row-major, stride-aware image. data points to raw bytes interpreted per
// dtype; pixel (x, y) channel c lives at data + y*stride + (x*channels + c)*elemsize.
typedef struct {
  int width;     // pixels
  int height;    // pixels
  int channels;  // e.g. 1 = gray, 3 = RGB, 4 = RGBA
  int stride;    // bytes per row (padding-aware, may exceed width*channels*elemsize)
  CvDtype dtype;
  uint8_t *data;
  int owns_data; // 1 if cv_free_image releases data; 0 for views and ROIs
} CvImage;

typedef struct {
  int x, y, w, h;
} CvRect;

/* Pixel access (dtype-aware). Always go through these, never y*width + x. */

#define CV_ROW_PTR(img, y) ((img)->data + (size_t)(y) * (img)->stride)
#define CV_AT_U8(img, x, y, c)                                                 \
  (((uint8_t *)CV_ROW_PTR(img, y))[(size_t)(x) * (img)->channels + (c)])
#define CV_AT_F32(img, x, y, c)                                                \
  (((float *)CV_ROW_PTR(img, y))[(size_t)(x) * (img)->channels + (c)])

/* Assertions */

#define CV_ASSERT_IMAGE(img)                                                   \
  do {                                                                         \
    CV_ASSERT((img) != NULL);                                                  \
    CV_ASSERT((img)->data != NULL);                                            \
    CV_ASSERT((img)->width > 0 && (img)->height > 0 && (img)->channels > 0);   \
    CV_ASSERT((size_t)(img)->stride >=                                         \
              (size_t)(img)->width * (img)->channels *                         \
                  cv_dtype_size((img)->dtype));                                \
  } while (0)
#define CV_ASSERT_DTYPE(img, dt) CV_ASSERT((img)->dtype == (dt))

/* Public API */

CVDEF size_t cv_dtype_size(CvDtype dtype);

CVDEF CvImage *cv_image(int width, int height, int channels, CvDtype dtype);
CVDEF CvImage *cv_image_from(int width, int height, int channels, CvDtype dtype,
                             const void *data);
CVDEF CvImage *cv_image_view(void *data, int width, int height, int channels,
                             int stride, CvDtype dtype);
CVDEF CvImage *cv_image_roi(const CvImage *parent, CvRect r);
CVDEF void cv_free_image(CvImage *img);

CVDEF CvImage *cv_copy(const CvImage *img);
CVDEF void cv_deep_copy(CvImage *out, const CvImage *src);
CVDEF CvImage *cv_rdeep_copy(const CvImage *img);

/* Color conversion */

// Convert an RGB (3-channel) or RGBA (4-channel, alpha ignored) image to a
// single-channel grayscale image using ITU-R BT.601 luma weights. dst must be
// preallocated with 1 channel, the same dimensions and dtype as src.
CVDEF void cv_gray(CvImage *dst, const CvImage *src);
CVDEF CvImage *cv_rgray(const CvImage *src);

#ifdef CV_IMPLEMENTATION

#include <stdlib.h>
#include <string.h>

CVDEF size_t cv_dtype_size(CvDtype dtype) {
  switch (dtype) {
  case CV_U8:
    return 1;
  case CV_F32:
    return 4;
  }
  return 0;
}

// Padded, SIMD-friendly stride in bytes for an owned image.
static int cv_default_stride_(int width, int channels, CvDtype dtype) {
  size_t row = (size_t)width * channels * cv_dtype_size(dtype);
  return (int)CV_ALIGN_UP(row, CV_ALIGN);
}

// Allocate and populate a CvImage header; data and owns_data set by caller.
static CvImage *cv_image_header_(int width, int height, int channels,
                                 CvDtype dtype, int stride) {
  CvImage *img = (CvImage *)CV_MALLOC(sizeof(CvImage));
  CV_ASSERT(img != NULL);
  img->width = width;
  img->height = height;
  img->channels = channels;
  img->stride = stride;
  img->dtype = dtype;
  img->data = NULL;
  img->owns_data = 0;
  return img;
}

CVDEF CvImage *cv_image(int width, int height, int channels, CvDtype dtype) {
  CV_ASSERT(width > 0 && height > 0 && channels > 0);
  int stride = cv_default_stride_(width, channels, dtype);
  CvImage *img = cv_image_header_(width, height, channels, dtype, stride);
  size_t bytes = (size_t)height * stride;
  img->data = (uint8_t *)CV_ALIGNED_ALLOC(CV_ALIGN, bytes);
  CV_ASSERT(img->data != NULL);
  memset(img->data, 0, bytes);
  img->owns_data = 1;
  return img;
}

CVDEF CvImage *cv_image_from(int width, int height, int channels, CvDtype dtype,
                             const void *data) {
  CV_ASSERT(data != NULL);
  CvImage *img = cv_image(width, height, channels, dtype);
  size_t row = (size_t)width * channels * cv_dtype_size(dtype);
  const uint8_t *src = (const uint8_t *)data;
  for (int y = 0; y < height; y++) {
    memcpy(img->data + (size_t)y * img->stride, src + (size_t)y * row, row);
  }
  return img;
}

CVDEF CvImage *cv_image_view(void *data, int width, int height, int channels,
                             int stride, CvDtype dtype) {
  CV_ASSERT(data != NULL);
  CV_ASSERT(width > 0 && height > 0 && channels > 0);
  CV_ASSERT((size_t)stride >=
            (size_t)width * channels * cv_dtype_size(dtype));
  CvImage *img = cv_image_header_(width, height, channels, dtype, stride);
  img->data = (uint8_t *)data;
  img->owns_data = 0;
  return img;
}

CVDEF CvImage *cv_image_roi(const CvImage *parent, CvRect r) {
  CV_ASSERT_IMAGE(parent);
  CV_ASSERT(r.x >= 0 && r.y >= 0 && r.w > 0 && r.h > 0);
  CV_ASSERT(r.x + r.w <= parent->width && r.y + r.h <= parent->height);
  CvImage *img = cv_image_header_(r.w, r.h, parent->channels, parent->dtype,
                                  parent->stride);
  size_t off = (size_t)r.y * parent->stride +
               (size_t)r.x * parent->channels * cv_dtype_size(parent->dtype);
  img->data = parent->data + off;
  img->owns_data = 0;
  return img;
}

CVDEF void cv_free_image(CvImage *img) {
  if (img == NULL) {
    return;
  }
  if (img->owns_data && img->data != NULL) {
    CV_ALIGNED_FREE(img->data);
  }
  CV_FREE(img);
}

CVDEF CvImage *cv_copy(const CvImage *img) {
  CV_ASSERT(img != NULL);
  CvImage *out = (CvImage *)CV_MALLOC(sizeof(CvImage));
  CV_ASSERT(out != NULL);
  *out = *img;
  out->owns_data = 0; // shares data with the original, which retains ownership
  return out;
}

CVDEF void cv_deep_copy(CvImage *out, const CvImage *src) {
  CV_ASSERT_IMAGE(out);
  CV_ASSERT_IMAGE(src);
  CV_ASSERT(out->width == src->width && out->height == src->height &&
            out->channels == src->channels && out->dtype == src->dtype);
  size_t row = (size_t)src->width * src->channels * cv_dtype_size(src->dtype);
  for (int y = 0; y < src->height; y++) {
    memcpy(out->data + (size_t)y * out->stride,
           src->data + (size_t)y * src->stride, row);
  }
}

CVDEF CvImage *cv_rdeep_copy(const CvImage *img) {
  CV_ASSERT_IMAGE(img);
  CvImage *out = cv_image(img->width, img->height, img->channels, img->dtype);
  cv_deep_copy(out, img);
  return out;
}

/* Color conversion */

// ITU-R BT.601 luma weights
#define CV_LUMA_R 0.299f
#define CV_LUMA_G 0.587f
#define CV_LUMA_B 0.114f

static void cv__gray_u8(CvImage *dst, const CvImage *src) {
  for (int y = 0; y < src->height; y++) {
    for (int x = 0; x < src->width; x++) {
      float r = (float)CV_AT_U8(src, x, y, 0);
      float g = (float)CV_AT_U8(src, x, y, 1);
      float b = (float)CV_AT_U8(src, x, y, 2);
      float l = CV_LUMA_R * r + CV_LUMA_G * g + CV_LUMA_B * b;
      CV_AT_U8(dst, x, y, 0) = (uint8_t)(l + 0.5f);
    }
  }
}

static void cv__gray_f32(CvImage *dst, const CvImage *src) {
  for (int y = 0; y < src->height; y++) {
    for (int x = 0; x < src->width; x++) {
      float r = CV_AT_F32(src, x, y, 0);
      float g = CV_AT_F32(src, x, y, 1);
      float b = CV_AT_F32(src, x, y, 2);
      CV_AT_F32(dst, x, y, 0) = CV_LUMA_R * r + CV_LUMA_G * g + CV_LUMA_B * b;
    }
  }
}

CVDEF void cv_gray(CvImage *dst, const CvImage *src) {
  CV_ASSERT_IMAGE(src);
  CV_ASSERT_IMAGE(dst);
  CV_ASSERT(src->channels == 3 || src->channels == 4);
  CV_ASSERT(dst->channels == 1);
  CV_ASSERT(dst->width == src->width && dst->height == src->height);
  CV_ASSERT(dst->dtype == src->dtype);
  switch (src->dtype) {
  case CV_U8:
    cv__gray_u8(dst, src);
    break;
  case CV_F32:
    cv__gray_f32(dst, src);
    break;
  }
}

CVDEF CvImage *cv_rgray(const CvImage *src) {
  CV_ASSERT_IMAGE(src);
  CvImage *dst = cv_image(src->width, src->height, 1, src->dtype);
  cv_gray(dst, src);
  return dst;
}

#endif // CV_IMPLEMENTATION

#endif // CV_H_
