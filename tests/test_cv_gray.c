#define CVDEF static inline
#define CV_IMPLEMENTATION
#include "cv.h"
#include "test.h"

#include <math.h>
#include <stdint.h>

static void test_gray_u8_rgb(void) {
  TEST_BEGIN("cv_gray u8 RGB (BT.601 luma)");
  // (255,0,0) (0,255,0) (0,0,255) (255,255,255) (10,20,30)
  uint8_t px[5 * 3] = {255, 0,   0,   0,   255, 0,   0,  0,
                       255, 255, 255, 255, 10,  20,  30};
  CvImage *src = cv_image_from(5, 1, 3, CV_U8, px);
  CvImage *dst = cv_image(5, 1, 1, CV_U8);
  cv_gray(dst, src);

  CHECK(CV_AT_U8(dst, 0, 0, 0) == 76);  // 0.299*255 + .5
  CHECK(CV_AT_U8(dst, 1, 0, 0) == 150); // 0.587*255 + .5
  CHECK(CV_AT_U8(dst, 2, 0, 0) == 29);  // 0.114*255 + .5
  CHECK(CV_AT_U8(dst, 3, 0, 0) == 255); // white
  CHECK(CV_AT_U8(dst, 4, 0, 0) == 18);  // 18.15 + .5

  cv_free_image(src);
  cv_free_image(dst);
  TEST_END();
}

static void test_gray_f32_rgb(void) {
  TEST_BEGIN("cv_gray f32 RGB");
  float px[3 * 3] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  CvImage *src = cv_image_from(3, 1, 3, CV_F32, px);
  CvImage *dst = cv_image(3, 1, 1, CV_F32);
  cv_gray(dst, src);

  CHECK_FLOAT_EQ(CV_AT_F32(dst, 0, 0, 0), 0.299f);
  CHECK_FLOAT_EQ(CV_AT_F32(dst, 1, 0, 0), 0.587f);
  CHECK_FLOAT_EQ(CV_AT_F32(dst, 2, 0, 0), 0.114f);

  cv_free_image(src);
  cv_free_image(dst);
  TEST_END();
}

static void test_gray_u8_rgba_ignores_alpha(void) {
  TEST_BEGIN("cv_gray u8 RGBA ignores alpha");
  uint8_t px[2 * 4] = {255, 0, 0, 128, 0, 255, 0, 255};
  CvImage *src = cv_image_from(2, 1, 4, CV_U8, px);
  CvImage *dst = cv_image(2, 1, 1, CV_U8);
  cv_gray(dst, src);

  CHECK(CV_AT_U8(dst, 0, 0, 0) == 76);  // alpha 128 ignored
  CHECK(CV_AT_U8(dst, 1, 0, 0) == 150); // alpha 255 ignored

  cv_free_image(src);
  cv_free_image(dst);
  TEST_END();
}

static void test_rgray_allocates(void) {
  TEST_BEGIN("cv_rgray allocates a 1-channel image");
  uint8_t px[3] = {10, 20, 30};
  CvImage *src = cv_image_from(1, 1, 3, CV_U8, px);
  CvImage *dst = cv_rgray(src);

  CHECK(dst != NULL);
  CHECK(dst->channels == 1);
  CHECK(dst->width == 1 && dst->height == 1);
  CHECK(dst->dtype == CV_U8);
  CHECK(dst->owns_data == 1);
  CHECK(CV_AT_U8(dst, 0, 0, 0) == 18); // 0.299*10+0.587*20+0.114*30 = 18.15

  cv_free_image(src);
  cv_free_image(dst);
  TEST_END();
}

int main(void) {
  printf("libcv %s (%s)\n", CV_VERSION, CV_ARCH);
  test_gray_u8_rgb();
  test_gray_f32_rgb();
  test_gray_u8_rgba_ignores_alpha();
  test_rgray_allocates();
  TEST_SUMMARY();
}
