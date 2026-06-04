# libcv

An stb single-file computer vision library in pure C, modeled on
[libmat](../libmat). SIMD-optimized (NEON / AVX2 / scalar fallback), zero-friction to drop in.

> **Status:** scaffolding. No API yet.

## Layout

libcv ships as one header with two layers sharing it:

- **Core** — image processing (color, resize, filtering, morphology, edges).
  Depends only on libc. Genuinely single-file stb.
- **Geometry** — camera calibration, homography, pose, fitting. **Requires
  [libmat](../libmat)** for linear algebra (SVD/solve). There is no
  linear-algebra-free path for these algorithms. Compiled only when
  `CV_WITH_LINALG` is defined.

So libcv is stb-*style*, not stb-*pure*: a core-only build is a pure single
file; a full build is two drop-in headers (`cv.h` + `mat.h`).

## Usage

```c
#define CV_IMPLEMENTATION
#include "cv.h"
```

In all other translation units, just `#include "cv.h"`.

## Build

```sh
make            # build examples + tests
make check      # run tests
make bench      # run ZAP benchmarks
./generate_compile_flags.sh > compile_flags.txt   # clangd support
```
