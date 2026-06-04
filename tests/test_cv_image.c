#define CVDEF static inline
#define CV_IMPLEMENTATION
#include "cv.h"
#include "test.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>

static void test_dtype_size(void) {
  TEST_BEGIN("cv_dtype_size");
  CHECK(cv_dtype_size(CV_U8) == 1);
  CHECK(cv_dtype_size(CV_F32) == 4);
  TEST_END();
}

static void test_image_alloc(void) {
  TEST_BEGIN("cv_image alloc: dims, stride padding, alignment, zeroed");
  CvImage *img = cv_image(5, 4, 3, CV_U8); // row = 15 bytes -> padded to 32

  CHECK(img != NULL);
  CHECK(img->width == 5 && img->height == 4 && img->channels == 3);
  CHECK(img->dtype == CV_U8);
  CHECK(img->owns_data == 1);

  // stride padded to a CV_ALIGN multiple and >= packed row
  CHECK((size_t)img->stride >= (size_t)5 * 3 * cv_dtype_size(CV_U8));
  CHECK(img->stride % CV_ALIGN == 0);

  // base pointer aligned to CV_ALIGN
  CHECK(((uintptr_t)img->data % CV_ALIGN) == 0);

  // freshly allocated data is zeroed
  int all_zero = 1;
  for (int y = 0; y < img->height; y++) {
    for (int x = 0; x < img->width; x++) {
      for (int c = 0; c < img->channels; c++) {
        if (CV_AT_U8(img, x, y, c) != 0) {
          all_zero = 0;
        }
      }
    }
  }
  CHECK(all_zero);

  cv_free_image(img);
  TEST_END();
}

static void test_f32_stride(void) {
  TEST_BEGIN("cv_image f32 stride padding");
  CvImage *img = cv_image(5, 2, 1, CV_F32); // row = 20 bytes -> padded to 32
  CHECK(img->stride % CV_ALIGN == 0);
  CHECK((size_t)img->stride >= (size_t)5 * 1 * cv_dtype_size(CV_F32));
  CHECK(((uintptr_t)img->data % CV_ALIGN) == 0);

  CV_AT_F32(img, 4, 1, 0) = 3.5f;
  CHECK_FLOAT_EQ(CV_AT_F32(img, 4, 1, 0), 3.5f);
  cv_free_image(img);
  TEST_END();
}

static void test_image_from(void) {
  TEST_BEGIN("cv_image_from copies packed data across stride");
  uint8_t packed[3 * 2 * 1] = {10, 20, 30, 40, 50, 60}; // 3 wide, 2 high, 1 chan
  CvImage *img = cv_image_from(3, 2, 1, CV_U8, packed);

  CHECK(CV_AT_U8(img, 0, 0, 0) == 10);
  CHECK(CV_AT_U8(img, 1, 0, 0) == 20);
  CHECK(CV_AT_U8(img, 2, 0, 0) == 30);
  CHECK(CV_AT_U8(img, 0, 1, 0) == 40);
  CHECK(CV_AT_U8(img, 1, 1, 0) == 50);
  CHECK(CV_AT_U8(img, 2, 1, 0) == 60);

  cv_free_image(img);
  TEST_END();
}

static void test_view(void) {
  TEST_BEGIN("cv_image_view wraps caller memory without owning it");
  int w = 4, h = 3, stride = w; // tightly packed caller buffer
  uint8_t *buf = (uint8_t *)malloc((size_t)h * stride);
  for (int i = 0; i < h * stride; i++) {
    buf[i] = (uint8_t)i;
  }

  CvImage *view = cv_image_view(buf, w, h, 1, stride, CV_U8);
  CHECK(view->owns_data == 0);
  CHECK(view->data == buf);
  CHECK(CV_AT_U8(view, 2, 1, 0) == (uint8_t)(1 * stride + 2));

  cv_free_image(view); // must NOT free buf
  // buf still valid here (ASan would catch a use-after-free)
  buf[0] = 99;
  CHECK(buf[0] == 99);
  free(buf);
  TEST_END();
}

static void test_roi_zero_copy(void) {
  TEST_BEGIN("cv_image_roi is zero-copy onto parent");
  CvImage *parent = cv_image(8, 8, 1, CV_U8);
  for (int y = 0; y < 8; y++) {
    for (int x = 0; x < 8; x++) {
      CV_AT_U8(parent, x, y, 0) = (uint8_t)(y * 8 + x);
    }
  }

  CvRect r = {2, 3, 4, 4};
  CvImage *roi = cv_image_roi(parent, r);
  CHECK(roi->owns_data == 0);
  CHECK(roi->width == 4 && roi->height == 4);
  CHECK(roi->stride == parent->stride);
  CHECK(roi->data == parent->data + (size_t)3 * parent->stride + 2);

  // reads map to the parent
  CHECK(CV_AT_U8(roi, 0, 0, 0) == (uint8_t)(3 * 8 + 2));
  CHECK(CV_AT_U8(roi, 3, 3, 0) == (uint8_t)(6 * 8 + 5));

  // writes are visible in the parent
  CV_AT_U8(roi, 1, 1, 0) = 200;
  CHECK(CV_AT_U8(parent, 3, 4, 0) == 200);

  cv_free_image(roi); // must NOT free parent's data
  CHECK(CV_AT_U8(parent, 0, 0, 0) == 0);
  cv_free_image(parent);
  TEST_END();
}

static void test_shallow_copy(void) {
  TEST_BEGIN("cv_copy shares data, does not double-free");
  CvImage *img = cv_image(4, 4, 1, CV_U8);
  CV_AT_U8(img, 0, 0, 0) = 42;

  CvImage *shal = cv_copy(img);
  CHECK(shal->data == img->data);
  CHECK(shal->owns_data == 0);
  CHECK(CV_AT_U8(shal, 0, 0, 0) == 42);

  cv_free_image(shal); // frees only the header, not the shared data
  CHECK(CV_AT_U8(img, 0, 0, 0) == 42);
  cv_free_image(img);
  TEST_END();
}

static void test_deep_copy(void) {
  TEST_BEGIN("cv_rdeep_copy reproduces pixels, independent buffer");
  CvImage *src = cv_image(5, 3, 3, CV_U8); // padded stride
  for (int y = 0; y < 3; y++) {
    for (int x = 0; x < 5; x++) {
      for (int c = 0; c < 3; c++) {
        CV_AT_U8(src, x, y, c) = (uint8_t)(x * 31 + y * 7 + c);
      }
    }
  }

  CvImage *dst = cv_rdeep_copy(src);
  CHECK(dst->owns_data == 1);
  CHECK(dst->data != src->data);

  int equal = 1;
  for (int y = 0; y < 3; y++) {
    for (int x = 0; x < 5; x++) {
      for (int c = 0; c < 3; c++) {
        if (CV_AT_U8(dst, x, y, c) != CV_AT_U8(src, x, y, c)) {
          equal = 0;
        }
      }
    }
  }
  CHECK(equal);

  // mutating src must not affect dst
  CV_AT_U8(src, 0, 0, 0) = 255;
  CHECK(CV_AT_U8(dst, 0, 0, 0) == 0);

  cv_free_image(src);
  cv_free_image(dst);
  TEST_END();
}

int main(void) {
  printf("libcv %s (%s)\n", CV_VERSION, CV_ARCH);
  test_dtype_size();
  test_image_alloc();
  test_f32_stride();
  test_image_from();
  test_view();
  test_roi_zero_copy();
  test_shallow_copy();
  test_deep_copy();
  TEST_SUMMARY();
}
