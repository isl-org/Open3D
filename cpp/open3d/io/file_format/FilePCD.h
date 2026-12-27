// ----------------------------------------------------------------------------
// -                        Open3D: www.open3d.org                            -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2026 www.open3d.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

#include <cstdio>
#include <memory>
#include <string>
#include <vector>

namespace open3d {
namespace utility {
class CountingProgressReporter;
}
namespace io {
namespace pcd {

enum class PCDDataType { ASCII, BINARY, BINARY_COMPRESSED };

struct PCLPointField {
    std::string name;
    int size = 4;
    char type = 'F';
    int count = 1;
    int count_offset = 0;
    int offset = 0;
};

struct PCDHeader {
    std::string version;
    std::vector<PCLPointField> fields;
    int width = 0;
    int height = 0;
    int points = 0;
    PCDDataType datatype = PCDDataType::ASCII;
    int elementnum = 0;
    int pointsize = 0;
    bool has_normals = false;
    bool has_colors = false;
};

// Parse the shared layout and reject invalid offsets before reading point data.
bool ReadPCDHeader(FILE *file, PCDHeader &header);

// Read exactly the compressed block described by the validated point layout.
std::unique_ptr<char[]> ReadCompressedPCDData(
        FILE *file,
        const PCDHeader &header,
        utility::CountingProgressReporter &reporter);

}  // namespace pcd
}  // namespace io
}  // namespace open3d
