// ----------------------------------------------------------------------------
// -                        Open3D: www.open3d.org                            -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2026 www.open3d.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "open3d/io/file_format/FilePCD.h"

#include <liblzf/lzf.h>

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <locale>
#include <unordered_set>

#include "open3d/io/FileFormatIO.h"
#include "open3d/io/PointCloudIO.h"
#include "open3d/utility/FileSystem.h"
#include "open3d/utility/Helper.h"
#include "open3d/utility/Logging.h"
#include "open3d/utility/ProgressReporters.h"

// References for PCD file IO
// http://pointclouds.org/documentation/tutorials/pcd_file_format.html
// https://github.com/PointCloudLibrary/pcl/blob/master/io/src/pcd_io.cpp
// https://www.mathworks.com/matlabcentral/fileexchange/40382-matlab-to-point-cloud-library

namespace open3d {

namespace io {
namespace pcd {
namespace {

bool ParsePositiveInt(const std::string &token, int &value) {
    const char *end = token.data() + token.size();
    const auto result =
            std::from_chars(token.data() + (token.front() == '+'), end, value);
    return result.ec == std::errc{} && result.ptr == end && value > 0;
}

bool InitializeLayout(PCDHeader &header) {
    std::unordered_set<std::string> names;
    for (auto &field : header.fields) {
        if (field.name != "_" && !names.insert(field.name).second) {
            utility::LogWarning("Duplicate PCD field '{}'.", field.name);
            return false;
        }
        const auto bytes = static_cast<std::int64_t>(field.size) * field.count;
        if (bytes > std::numeric_limits<int>::max() - header.pointsize) {
            utility::LogWarning("PCD point layout is too large.");
            return false;
        }
        field.offset = header.pointsize;
        field.count_offset = header.elementnum;
        header.pointsize += static_cast<int>(bytes);
        header.elementnum += field.count;
    }
    if (!names.count("x") || !names.count("y") || !names.count("z")) {
        utility::LogWarning("PCD position fields must include x, y, and z.");
        return false;
    }

    const auto normals = names.count("normal_x") + names.count("normal_y") +
                         names.count("normal_z");
    if (normals != 0 && normals != 3) {
        utility::LogWarning(
                "PCD normal fields must include normal_x, normal_y, and "
                "normal_z.");
        return false;
    }
    header.has_normals = normals == 3;
    header.has_colors = names.count("rgb") || names.count("rgba");

    // PCL uses "_" for padding. Preserve its offsets but never decode it.
    header.fields.erase(
            std::remove_if(
                    header.fields.begin(), header.fields.end(),
                    [](const PCLPointField &f) { return f.name == "_"; }),
            header.fields.end());
    return true;
}

}  // namespace

bool ReadPCDHeader(FILE *file, PCDHeader &header) {
    char line_buffer[DEFAULT_IO_BUFFER_SIZE];
    while (fgets(line_buffer, sizeof(line_buffer), file)) {
        const auto tokens = utility::SplitString(line_buffer, "\t\r\n ");
        if (tokens.empty() || tokens[0][0] == '#') {
            continue;
        }
        const auto &key = tokens[0];
        if (key == "VERSION" && tokens.size() >= 2) {
            header.version = tokens[1];
        } else if (key == "FIELDS" || key == "COLUMNS") {
            header.fields.assign(tokens.size() - 1, PCLPointField{});
            for (std::size_t i = 0; i < header.fields.size(); ++i) {
                header.fields[i].name = tokens[i + 1];
            }
        } else if (key == "SIZE" || key == "TYPE" || key == "COUNT") {
            if (tokens.size() != header.fields.size() + 1) {
                return false;
            }
            for (std::size_t i = 0; i < header.fields.size(); ++i) {
                auto &field = header.fields[i];
                if (key == "TYPE") {
                    if (tokens[i + 1].size() != 1) {
                        return false;
                    }
                    field.type = tokens[i + 1][0];
                } else if (!ParsePositiveInt(
                                   tokens[i + 1],
                                   key == "SIZE" ? field.size : field.count)) {
                    return false;
                }
            }
        } else if (key == "WIDTH" || key == "HEIGHT" || key == "POINTS") {
            int value;
            if (tokens.size() < 2 || !ParsePositiveInt(tokens[1], value)) {
                return false;
            }
            if (key == "WIDTH") {
                header.width = value;
            } else if (key == "HEIGHT") {
                header.height = value;
            } else {
                header.points = value;
            }
        } else if (key == "DATA") {
            if (tokens.size() < 2) {
                return false;
            }
            if (tokens[1] == "binary_compressed") {
                header.datatype = PCDDataType::BINARY_COMPRESSED;
            } else if (tokens[1] == "binary") {
                header.datatype = PCDDataType::BINARY;
            } else if (tokens[1] != "ascii") {
                return false;
            }

            const auto points =
                    static_cast<std::int64_t>(header.width) * header.height;
            if (header.points == 0) {
                if (points <= 0 || points > std::numeric_limits<int>::max()) {
                    return false;
                }
                header.points = static_cast<int>(points);
            } else if (header.width > 0 && header.height > 0 &&
                       points != header.points) {
                utility::LogWarning(
                        "PCD POINTS does not match WIDTH times HEIGHT.");
                return false;
            }
            return InitializeLayout(header);
        }
    }
    return false;
}

std::unique_ptr<char[]> ReadCompressedPCDData(
        FILE *file,
        const PCDHeader &header,
        utility::CountingProgressReporter &reporter) {
    reporter.SetTotal(100);
    reporter.Update(1);
    std::uint32_t sizes[2];
    if (fread(sizes, sizeof(sizes), 1, file) != 1) {
        utility::LogWarning("Failed to read PCD compressed block sizes.");
        return nullptr;
    }
    const auto compressed_size = sizes[0];
    const auto uncompressed_size = sizes[1];
    const auto expected_size =
            static_cast<std::uint64_t>(header.pointsize) * header.points;
    if (compressed_size == 0 || uncompressed_size != expected_size) {
        utility::LogWarning("PCD compressed block size does not match header.");
        return nullptr;
    }

    std::unique_ptr<char[]> compressed(new char[compressed_size]);
    reporter.Update(10);
    if (fread(compressed.get(), 1, compressed_size, file) != compressed_size) {
        utility::LogWarning("Failed to read PCD compressed block.");
        return nullptr;
    }

    std::unique_ptr<char[]> buffer(new char[uncompressed_size]);
    reporter.Update(20);
    if (lzf_decompress(compressed.get(), compressed_size, buffer.get(),
                       uncompressed_size) != uncompressed_size) {
        utility::LogWarning("Failed to decompress PCD block.");
        return nullptr;
    }
    return buffer;
}

}  // namespace pcd
}  // namespace io

namespace {
using namespace io;
using namespace io::pcd;

double UnpackBinaryPCDElement(const char *data_ptr,
                              const char type,
                              const int size) {
    const char type_uppercase = std::toupper(type, std::locale());
    if (type_uppercase == 'I') {
        if (size == 1) {
            std::int8_t data;
            memcpy(&data, data_ptr, sizeof(data));
            return (double)data;
        } else if (size == 2) {
            std::int16_t data;
            memcpy(&data, data_ptr, sizeof(data));
            return (double)data;
        } else if (size == 4) {
            std::int32_t data;
            memcpy(&data, data_ptr, sizeof(data));
            return (double)data;
        } else {
            return 0.0;
        }
    } else if (type_uppercase == 'U') {
        if (size == 1) {
            std::uint8_t data;
            memcpy(&data, data_ptr, sizeof(data));
            return (double)data;
        } else if (size == 2) {
            std::uint16_t data;
            memcpy(&data, data_ptr, sizeof(data));
            return (double)data;
        } else if (size == 4) {
            std::uint32_t data;
            memcpy(&data, data_ptr, sizeof(data));
            return (double)data;
        } else {
            return 0.0;
        }
    } else if (type_uppercase == 'F') {
        if (size == 4) {
            float data;
            memcpy(&data, data_ptr, sizeof(data));
            return (double)data;
        } else {
            return 0.0;
        }
    }
    return 0.0;
}

Eigen::Vector3d UnpackBinaryPCDColor(const char *data_ptr,
                                     const char type,
                                     const int size) {
    if (size == 4) {
        std::uint8_t data[4];
        memcpy(data, data_ptr, 4);
        // color data is packed in BGR order.
        return utility::ColorToDouble(data[2], data[1], data[0]);
    } else {
        return Eigen::Vector3d::Zero();
    }
}

double UnpackASCIIPCDElement(const char *data_ptr,
                             const char type,
                             const int size) {
    char *end;
    const char type_uppercase = std::toupper(type, std::locale());
    if (type_uppercase == 'I') {
        return (double)std::strtol(data_ptr, &end, 0);
    } else if (type_uppercase == 'U') {
        return (double)std::strtoul(data_ptr, &end, 0);
    } else if (type_uppercase == 'F') {
        return std::strtod(data_ptr, &end);
    }
    return 0.0;
}

Eigen::Vector3d UnpackASCIIPCDColor(const char *data_ptr,
                                    const char type,
                                    const int size) {
    if (size == 4) {
        std::uint8_t data[4] = {0, 0, 0, 0};
        char *end;
        const char type_uppercase = std::toupper(type, std::locale());
        if (type_uppercase == 'I') {
            std::int32_t value = std::strtol(data_ptr, &end, 0);
            memcpy(data, &value, 4);
        } else if (type_uppercase == 'U') {
            std::uint32_t value = std::strtoul(data_ptr, &end, 0);
            memcpy(data, &value, 4);
        } else if (type_uppercase == 'F') {
            float value = std::strtof(data_ptr, &end);
            memcpy(data, &value, 4);
        }
        return utility::ColorToDouble(data[2], data[1], data[0]);
    } else {
        return Eigen::Vector3d::Zero();
    }
}

bool ReadPCDData(FILE *file,
                 const PCDHeader &header,
                 geometry::PointCloud &pointcloud,
                 const ReadPointCloudOption &params) {
    utility::CountingProgressReporter reporter(params.update_progress);
    reporter.SetTotal(header.points);
    std::unique_ptr<char[]> decompressed;
    if (header.datatype == PCDDataType::BINARY_COMPRESSED) {
        decompressed = ReadCompressedPCDData(file, header, reporter);
        if (!decompressed) {
            pointcloud.Clear();
            return false;
        }
    }

    pointcloud.points_.resize(header.points);
    if (header.has_normals) {
        pointcloud.normals_.resize(header.points);
    }
    if (header.has_colors) {
        pointcloud.colors_.resize(header.points);
    }

    if (header.datatype == PCDDataType::ASCII) {
        char line_buffer[DEFAULT_IO_BUFFER_SIZE];
        int idx = 0;
        while (fgets(line_buffer, DEFAULT_IO_BUFFER_SIZE, file) &&
               idx < header.points) {
            std::string line(line_buffer);
            std::vector<std::string> strs =
                    utility::SplitString(line, "\t\r\n ");
            if ((int)strs.size() < header.elementnum) {
                continue;
            }
            for (size_t i = 0; i < header.fields.size(); i++) {
                const auto &field = header.fields[i];
                if (field.name == "x") {
                    pointcloud.points_[idx](0) = UnpackASCIIPCDElement(
                            strs[field.count_offset].c_str(), field.type,
                            field.size);
                } else if (field.name == "y") {
                    pointcloud.points_[idx](1) = UnpackASCIIPCDElement(
                            strs[field.count_offset].c_str(), field.type,
                            field.size);
                } else if (field.name == "z") {
                    pointcloud.points_[idx](2) = UnpackASCIIPCDElement(
                            strs[field.count_offset].c_str(), field.type,
                            field.size);
                } else if (field.name == "normal_x") {
                    pointcloud.normals_[idx](0) = UnpackASCIIPCDElement(
                            strs[field.count_offset].c_str(), field.type,
                            field.size);
                } else if (field.name == "normal_y") {
                    pointcloud.normals_[idx](1) = UnpackASCIIPCDElement(
                            strs[field.count_offset].c_str(), field.type,
                            field.size);
                } else if (field.name == "normal_z") {
                    pointcloud.normals_[idx](2) = UnpackASCIIPCDElement(
                            strs[field.count_offset].c_str(), field.type,
                            field.size);
                } else if (field.name == "rgb" || field.name == "rgba") {
                    pointcloud.colors_[idx] = UnpackASCIIPCDColor(
                            strs[field.count_offset].c_str(), field.type,
                            field.size);
                }
            }
            idx++;
            if (idx % 1000 == 0) {
                reporter.Update(idx);
            }
        }
    } else if (header.datatype == PCDDataType::BINARY) {
        std::unique_ptr<char[]> buffer(new char[header.pointsize]);
        for (int i = 0; i < header.points; i++) {
            if (fread(buffer.get(), header.pointsize, 1, file) != 1) {
                utility::LogWarning(
                        "[ReadPCDData] Failed to read data record.");
                pointcloud.Clear();
                return false;
            }
            for (const auto &field : header.fields) {
                if (field.name == "x") {
                    pointcloud.points_[i](0) =
                            UnpackBinaryPCDElement(buffer.get() + field.offset,
                                                   field.type, field.size);
                } else if (field.name == "y") {
                    pointcloud.points_[i](1) =
                            UnpackBinaryPCDElement(buffer.get() + field.offset,
                                                   field.type, field.size);
                } else if (field.name == "z") {
                    pointcloud.points_[i](2) =
                            UnpackBinaryPCDElement(buffer.get() + field.offset,
                                                   field.type, field.size);
                } else if (field.name == "normal_x") {
                    pointcloud.normals_[i](0) =
                            UnpackBinaryPCDElement(buffer.get() + field.offset,
                                                   field.type, field.size);
                } else if (field.name == "normal_y") {
                    pointcloud.normals_[i](1) =
                            UnpackBinaryPCDElement(buffer.get() + field.offset,
                                                   field.type, field.size);
                } else if (field.name == "normal_z") {
                    pointcloud.normals_[i](2) =
                            UnpackBinaryPCDElement(buffer.get() + field.offset,
                                                   field.type, field.size);
                } else if (field.name == "rgb" || field.name == "rgba") {
                    pointcloud.colors_[i] =
                            UnpackBinaryPCDColor(buffer.get() + field.offset,
                                                 field.type, field.size);
                }
            }
            if (i % 1000 == 0) {
                reporter.Update(i);
            }
        }
    } else if (header.datatype == PCDDataType::BINARY_COMPRESSED) {
        const auto points = static_cast<std::size_t>(header.points);
        for (const auto &field : header.fields) {
            const auto field_size =
                    static_cast<std::size_t>(field.size) * field.count;
            const char *base_ptr = decompressed.get() + field.offset * points;
            reporter.Update(20 + int(80.0 * field.offset / header.pointsize));
            if (field.name == "x") {
                for (std::size_t i = 0; i < points; ++i) {
                    pointcloud.points_[i](0) = UnpackBinaryPCDElement(
                            base_ptr + i * field_size, field.type, field.size);
                }
            } else if (field.name == "y") {
                for (std::size_t i = 0; i < points; ++i) {
                    pointcloud.points_[i](1) = UnpackBinaryPCDElement(
                            base_ptr + i * field_size, field.type, field.size);
                }
            } else if (field.name == "z") {
                for (std::size_t i = 0; i < points; ++i) {
                    pointcloud.points_[i](2) = UnpackBinaryPCDElement(
                            base_ptr + i * field_size, field.type, field.size);
                }
            } else if (field.name == "normal_x") {
                for (std::size_t i = 0; i < points; ++i) {
                    pointcloud.normals_[i](0) = UnpackBinaryPCDElement(
                            base_ptr + i * field_size, field.type, field.size);
                }
            } else if (field.name == "normal_y") {
                for (std::size_t i = 0; i < points; ++i) {
                    pointcloud.normals_[i](1) = UnpackBinaryPCDElement(
                            base_ptr + i * field_size, field.type, field.size);
                }
            } else if (field.name == "normal_z") {
                for (std::size_t i = 0; i < points; ++i) {
                    pointcloud.normals_[i](2) = UnpackBinaryPCDElement(
                            base_ptr + i * field_size, field.type, field.size);
                }
            } else if (field.name == "rgb" || field.name == "rgba") {
                for (std::size_t i = 0; i < points; ++i) {
                    pointcloud.colors_[i] = UnpackBinaryPCDColor(
                            base_ptr + i * field_size, field.type, field.size);
                }
            }
        }
    }
    reporter.Finish();
    return true;
}

bool GenerateHeader(const geometry::PointCloud &pointcloud,
                    const bool write_ascii,
                    const bool compressed,
                    PCDHeader &header) {
    if (!pointcloud.HasPoints()) {
        return false;
    }
    header.version = "0.7";
    header.width = (int)pointcloud.points_.size();
    header.height = 1;
    header.points = header.width;
    header.fields.clear();
    PCLPointField field;
    field.type = 'F';
    field.size = 4;
    field.count = 1;
    field.name = "x";
    header.fields.push_back(field);
    field.name = "y";
    header.fields.push_back(field);
    field.name = "z";
    header.fields.push_back(field);
    header.elementnum = 3;
    header.pointsize = 12;
    if (pointcloud.HasNormals()) {
        field.name = "normal_x";
        header.fields.push_back(field);
        field.name = "normal_y";
        header.fields.push_back(field);
        field.name = "normal_z";
        header.fields.push_back(field);
        header.elementnum += 3;
        header.pointsize += 12;
    }
    if (pointcloud.HasColors()) {
        // Pack RGB as uint32 (TYPE U), not float. The historical PCL "float"
        // packing is often a denormal; Intel FTZ/DAZ zeroes those on ASCII
        // write/read. Byte layout is unchanged; only the ASCII encoding and
        // TYPE differ. Readers already support U via UnpackASCIIPCDColor.
        field.name = "rgb";
        field.type = 'U';
        header.fields.push_back(field);
        header.elementnum++;
        header.pointsize += 4;
    }
    if (write_ascii) {
        header.datatype = PCDDataType::ASCII;
    } else {
        if (compressed) {
            header.datatype = PCDDataType::BINARY_COMPRESSED;
        } else {
            header.datatype = PCDDataType::BINARY;
        }
    }
    return true;
}

bool WritePCDHeader(FILE *file, const PCDHeader &header) {
    fprintf(file, "# .PCD v%s - Point Cloud Data file format\n",
            header.version.c_str());
    fprintf(file, "VERSION %s\n", header.version.c_str());
    fprintf(file, "FIELDS");
    for (const auto &field : header.fields) {
        fprintf(file, " %s", field.name.c_str());
    }
    fprintf(file, "\n");
    fprintf(file, "SIZE");
    for (const auto &field : header.fields) {
        fprintf(file, " %d", field.size);
    }
    fprintf(file, "\n");
    fprintf(file, "TYPE");
    for (const auto &field : header.fields) {
        fprintf(file, " %c", field.type);
    }
    fprintf(file, "\n");
    fprintf(file, "COUNT");
    for (const auto &field : header.fields) {
        fprintf(file, " %d", field.count);
    }
    fprintf(file, "\n");
    fprintf(file, "WIDTH %d\n", header.width);
    fprintf(file, "HEIGHT %d\n", header.height);
    fprintf(file, "VIEWPOINT 0 0 0 1 0 0 0\n");
    fprintf(file, "POINTS %d\n", header.points);

    switch (header.datatype) {
        case PCDDataType::BINARY:
            fprintf(file, "DATA binary\n");
            break;
        case PCDDataType::BINARY_COMPRESSED:
            fprintf(file, "DATA binary_compressed\n");
            break;
        case PCDDataType::ASCII:
        default:
            fprintf(file, "DATA ascii\n");
            break;
    }
    return true;
}

// Pack BGR color bytes into a uint32 (PCD rgb field). Same 4-byte layout as
// the historical float packing, but stored/printed as an integer so Intel
// FTZ/DAZ cannot destroy denormal bit patterns.
static std::uint32_t PackRGBToUint32(const Eigen::Vector3d &color) {
    auto rgb = utility::ColorToUint8(color);
    std::uint32_t bits = 0;
    std::uint8_t rgba[4] = {rgb(2), rgb(1), rgb(0), 0};
    std::memcpy(&bits, rgba, 4);
    return bits;
}

bool WritePCDData(FILE *file,
                  const PCDHeader &header,
                  const geometry::PointCloud &pointcloud,
                  const WritePointCloudOption &params) {
    bool has_normal = pointcloud.HasNormals();
    bool has_color = pointcloud.HasColors();
    utility::CountingProgressReporter reporter(params.update_progress);
    reporter.SetTotal(pointcloud.points_.size());
    if (header.datatype == PCDDataType::ASCII) {
        for (size_t i = 0; i < pointcloud.points_.size(); i++) {
            const auto &point = pointcloud.points_[i];
            fprintf(file, "%.10g %.10g %.10g", point(0), point(1), point(2));
            if (has_normal) {
                const auto &normal = pointcloud.normals_[i];
                fprintf(file, " %.10g %.10g %.10g", normal(0), normal(1),
                        normal(2));
            }
            if (has_color) {
                fprintf(file, " %u", PackRGBToUint32(pointcloud.colors_[i]));
            }
            fprintf(file, "\n");
            if (i % 1000 == 0) {
                reporter.Update(i);
            }
        }
    } else if (header.datatype == PCDDataType::BINARY) {
        std::unique_ptr<float[]> data(new float[header.elementnum]);
        for (size_t i = 0; i < pointcloud.points_.size(); i++) {
            const auto &point = pointcloud.points_[i];
            data[0] = (float)point(0);
            data[1] = (float)point(1);
            data[2] = (float)point(2);
            int idx = 3;
            if (has_normal) {
                const auto &normal = pointcloud.normals_[i];
                data[idx + 0] = (float)normal(0);
                data[idx + 1] = (float)normal(1);
                data[idx + 2] = (float)normal(2);
                idx += 3;
            }
            if (has_color) {
                const std::uint32_t bits =
                        PackRGBToUint32(pointcloud.colors_[i]);
                std::memcpy(&data[idx], &bits, 4);
            }
            fwrite(data.get(), sizeof(float), header.elementnum, file);
            if (i % 1000 == 0) {
                reporter.Update(i);
            }
        }
    } else if (header.datatype == PCDDataType::BINARY_COMPRESSED) {
        double report_total = double(pointcloud.points_.size() * 2);
        // 0%-50% packing into buffer
        // 50%-75% compressing buffer
        // 75%-100% writing compressed buffer
        reporter.SetTotal(int(report_total));
        int strip_size = header.points;
        std::uint32_t buffer_size =
                (std::uint32_t)(header.elementnum * header.points);
        std::unique_ptr<float[]> buffer(new float[buffer_size]);
        std::unique_ptr<float[]> buffer_compressed(new float[buffer_size * 2]);
        for (size_t i = 0; i < pointcloud.points_.size(); i++) {
            const auto &point = pointcloud.points_[i];
            buffer[0 * strip_size + i] = (float)point(0);
            buffer[1 * strip_size + i] = (float)point(1);
            buffer[2 * strip_size + i] = (float)point(2);
            int idx = 3;
            if (has_normal) {
                const auto &normal = pointcloud.normals_[i];
                buffer[(idx + 0) * strip_size + i] = (float)normal(0);
                buffer[(idx + 1) * strip_size + i] = (float)normal(1);
                buffer[(idx + 2) * strip_size + i] = (float)normal(2);
                idx += 3;
            }
            if (has_color) {
                const std::uint32_t bits =
                        PackRGBToUint32(pointcloud.colors_[i]);
                std::memcpy(&buffer[idx * strip_size + i], &bits, 4);
            }
            if (i % 1000 == 0) {
                reporter.Update(i);
            }
        }
        std::uint32_t buffer_size_in_bytes = buffer_size * sizeof(float);
        std::uint32_t size_compressed =
                lzf_compress(buffer.get(), buffer_size_in_bytes,
                             buffer_compressed.get(), buffer_size_in_bytes * 2);
        if (size_compressed == 0) {
            utility::LogWarning("[WritePCDData] Failed to compress data.");
            return false;
        }
        utility::LogDebug(
                "[WritePCDData] {:d} bytes data compressed into {:d} bytes.",
                buffer_size_in_bytes, size_compressed);
        reporter.Update(int(report_total * 0.75));
        fwrite(&size_compressed, sizeof(size_compressed), 1, file);
        fwrite(&buffer_size_in_bytes, sizeof(buffer_size_in_bytes), 1, file);
        fwrite(buffer_compressed.get(), 1, size_compressed, file);
    }
    reporter.Finish();
    return true;
}

}  // unnamed namespace

namespace io {
FileGeometry ReadFileGeometryTypePCD(const std::string &path) {
    return CONTAINS_POINTS;
}

bool ReadPointCloudFromPCD(const std::string &filename,
                           geometry::PointCloud &pointcloud,
                           const ReadPointCloudOption &params) {
    PCDHeader header;
    FILE *file = utility::filesystem::FOpen(filename.c_str(), "rb");
    if (file == NULL) {
        utility::LogWarning("Read PCD failed: unable to open file: {}",
                            filename);
        return false;
    }
    if (!ReadPCDHeader(file, header)) {
        utility::LogWarning("Read PCD failed: unable to parse header.");
        fclose(file);
        return false;
    }
    utility::LogDebug(
            "PCD header indicates {:d} fields, {:d} bytes per point, and {:d} "
            "points in total.",
            (int)header.fields.size(), header.pointsize, header.points);
    for (const auto &field : header.fields) {
        utility::LogDebug("{}, {}, {:d}, {:d}, {:d}", field.name.c_str(),
                          field.type, field.size, field.count, field.offset);
    }
    utility::LogDebug("Compression method is {:d}.", (int)header.datatype);
    utility::LogDebug("Normals: {};  colors: {}",
                      header.has_normals ? "yes" : "no",
                      header.has_colors ? "yes" : "no");
    if (!ReadPCDData(file, header, pointcloud, params)) {
        utility::LogWarning("Read PCD failed: unable to read data.");
        fclose(file);
        return false;
    }
    fclose(file);
    return true;
}

bool WritePointCloudToPCD(const std::string &filename,
                          const geometry::PointCloud &pointcloud,
                          const WritePointCloudOption &params) {
    PCDHeader header;
    if (!GenerateHeader(pointcloud, bool(params.write_ascii),
                        bool(params.compressed), header)) {
        utility::LogWarning("Write PCD failed: unable to generate header.");
        return false;
    }
    FILE *file = utility::filesystem::FOpen(filename.c_str(), "wb");
    if (file == NULL) {
        utility::LogWarning("Write PCD failed: unable to open file.");
        return false;
    }
    if (!WritePCDHeader(file, header)) {
        utility::LogWarning("Write PCD failed: unable to write header.");
        fclose(file);
        return false;
    }
    if (!WritePCDData(file, header, pointcloud, params)) {
        utility::LogWarning("Write PCD failed: unable to write data.");
        fclose(file);
        return false;
    }
    fclose(file);
    return true;
}

}  // namespace io
}  // namespace open3d
