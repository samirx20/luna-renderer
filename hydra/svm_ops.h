// The steps of a material's program (svm.slang SVM_*): what material.cpp writes, svm_cpu.h works out on the processor and
// renderPass.cpp moves.
#pragma once

#include <cstdint>

enum : uint32_t {
    SVM_CONST4 = 0,
    SVM_TEX_COORD = 1,
    SVM_MAPPING = 2,
    SVM_IMAGE_TEX = 3,
    SVM_NOISE_TEX = 4,
    SVM_VORONOI_TEX = 5,
    SVM_BRICK_TEX = 6,
    SVM_WAVE_TEX = 7,
    SVM_GRADIENT_TEX = 8,
    SVM_CHECKER_TEX = 9,
    SVM_WHITE_NOISE = 10,
    SVM_RGB_RAMP = 11,
    SVM_MATH = 12,
    SVM_VECTOR_MATH = 13,
    SVM_MAP_RANGE = 14,
    SVM_MIX_COLOR = 15,
    SVM_HSV = 16,
    SVM_COLOR_UNARY = 17,
    SVM_SEP_COMB = 18,
    SVM_OBJECT_INFO = 19,
    SVM_GEOMETRY = 20,
    SVM_FRESNEL_LAYER = 21,
    SVM_AMBIENT_OCCLUSION = 22,
    SVM_BLACKBODY = 23,
    SVM_NORMAL_MAP = 24,
    SVM_SET_BSDF = 25,
    SVM_MIX_CLOSURE = 26,
    SVM_BUMP_HEIGHT = 27,
    SVM_BEVEL = 28,
    SVM_ATTRIBUTE = 29,
    // svm_more.slang
    SVM_SPACE = 30,
    SVM_RAY = 31,
    SVM_ROTATE = 32,
    SVM_CURVES = 33,
    SVM_MAGIC_TEX = 34,
    SVM_RADIAL_TILE = 35,
    SVM_GABOR_TEX = 36,
    SVM_WIREFRAME = 37,
    SVM_RAYCAST = 38,
    // svm.slang
    SVM_WRITE_PASS = 39,
    SVM_LAYER = 40,
};
