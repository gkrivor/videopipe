#include "decoder_context.hpp"
#include <stdexcept>
#include <cstring>
#include <algorithm>

struct DataChunk {
    uint8_t* m_data = nullptr;
    size_t m_size = 0;
    int64_t m_pts = 0;
};

std::chrono::milliseconds DecoderContext::c_timestamp{0};
int DecoderContext::c_device_count = 0;

DecoderContext::DecoderContext() = default;

DecoderContext::~DecoderContext() {
    destroy_parser();
    destroy_decoder();
    clear_chunks();
    clear_bitstream();
}

void DecoderContext::init_device_count() {
    if (c_device_count == 0) {
        hipError_t err = hipGetDeviceCount(&c_device_count);
        if (err != hipSuccess) {
            throw std::runtime_error("hipGetDeviceCount failed");
        }
    }
}

int DecoderContext::handle_sequence(void* user_data, RocdecVideoFormat* format) {
    auto* ctx = static_cast<DecoderContext*>(user_data);
    ctx->m_decode_surfaces = format->min_num_decode_surfaces;
    ctx->create_decoder(format);
    return format->min_num_decode_surfaces;
}

int DecoderContext::handle_decode(void* user_data, RocdecPicParams* params) {
    auto* ctx = static_cast<DecoderContext*>(user_data);
    rocDecStatus status = rocDecDecodeFrame(ctx->m_decoder, params);
    if (status != ROCDEC_SUCCESS) {
        throw std::runtime_error("rocDecDecodeFrame failed");
    }
    ctx->m_decoding_frames++;
    return 1;
}

int DecoderContext::handle_display(void* user_data, RocdecParserDispInfo* display_info) {
    auto* ctx = static_cast<DecoderContext*>(user_data);

    RocdecProcParams params = {};
    params.progressive_frame = display_info->progressive_frame;
    params.top_field_first = display_info->top_field_first;

    DecoderCallback decoder_callback_info;
    decoder_callback_info.m_decoder_context = ctx;
    decoder_callback_info.m_display_index = static_cast<uint64_t>(display_info->picture_index);
    decoder_callback_info.m_frame_width = ctx->m_coded_width;
    decoder_callback_info.m_frame_height = ctx->m_coded_height;
    decoder_callback_info.m_hip_stream = ctx->m_hip_stream;

    rocDecStatus status = rocDecGetVideoFrame(
        ctx->m_decoder,
        display_info->picture_index,
        decoder_callback_info.m_dev_mem_ptr,
        decoder_callback_info.m_pitch,
        &params);
    if (status != ROCDEC_SUCCESS) {
        throw std::runtime_error("rocDecGetVideoFrame failed");
    }

    for (auto& [callback_func, call_data] : ctx->m_decoder_callbacks) {
        callback_func(decoder_callback_info, call_data);
        if (decoder_callback_info.m_stop) {
            break;
        }
    }

    // Count the frame as complete only after its callbacks have run (e.g. the
    // model has taken the frame), so has_tasks() stays true until every frame
    // has actually been handed off downstream.
    ctx->m_decoding_frames--;
    ctx->m_decoded_frames++;

    return 1;
}

void DecoderContext::create_parser() {
    if (m_parser != nullptr) {
        destroy_parser();
    }

    RocdecParserParams parser_params = {};
    parser_params.user_data = this;
    parser_params.codec_type = rocDecVideoCodec_HEVC;
    parser_params.clock_rate = 1000;
    parser_params.max_num_decode_surfaces = MAX_DECODE_SURFACES;
    parser_params.max_display_delay = 1;
    parser_params.pfn_sequence_callback = handle_sequence;
    parser_params.pfn_decode_picture = handle_decode;
    parser_params.pfn_display_picture = handle_display;

    rocDecStatus status = rocDecCreateVideoParser(&m_parser, &parser_params);
    if (status != ROCDEC_SUCCESS) {
        throw std::runtime_error("rocDecCreateVideoParser failed");
    }
}

void DecoderContext::destroy_parser() {
    if (m_parser != nullptr) {
        rocDecDestroyVideoParser(m_parser);
        m_parser = nullptr;
    }
}

void DecoderContext::create_decoder(RocdecVideoFormat* format) {
    if (m_decoder != nullptr) {
        destroy_decoder();
    }

    RocDecoderCreateInfo create_info = {};
    create_info.device_id = static_cast<uint8_t>(m_device_id);
    create_info.codec_type = format->codec;
    create_info.chroma_format = format->chroma_format;
    create_info.width = format->coded_width;
    create_info.height = format->coded_height;
    create_info.num_decode_surfaces = format->min_num_decode_surfaces;
    create_info.bit_depth_minus_8 = format->bit_depth_luma_minus8;
    create_info.target_width = (format->display_area.right - format->display_area.left + 1) & ~1;
    create_info.target_height = (format->display_area.bottom - format->display_area.top + 1) & ~1;
    create_info.max_width = create_info.width;
    create_info.max_height = create_info.height;

    RocdecDecodeCaps decoder_caps = {};
    decoder_caps.device_id = static_cast<uint8_t>(m_device_id);
    decoder_caps.codec_type = create_info.codec_type;
    decoder_caps.chroma_format = create_info.chroma_format;
    decoder_caps.bit_depth_minus_8 = create_info.bit_depth_minus_8;

    rocDecStatus status = rocDecGetDecoderCaps(&decoder_caps);
    if (status != ROCDEC_SUCCESS) {
        throw std::runtime_error("rocDecGetDecoderCaps failed");
    }
    if (!decoder_caps.is_supported) {
        throw std::runtime_error("Decoder configuration is not supported");
    }
    if (create_info.max_width > decoder_caps.max_width ||
        create_info.max_height > decoder_caps.max_height) {
        throw std::runtime_error("Resolution exceeds decoder capabilities");
    }

    status = rocDecCreateDecoder(&m_decoder, &create_info);
    if (status != ROCDEC_SUCCESS) {
        throw std::runtime_error("rocDecCreateDecoder failed");
    }

    m_coded_width = static_cast<uint16_t>(create_info.target_width);
    m_coded_height = static_cast<uint16_t>(create_info.target_height);
}

void DecoderContext::destroy_decoder() {
    if (m_decoder != nullptr) {
        rocDecDestroyDecoder(m_decoder);
        m_decoder = nullptr;
    }
}

void DecoderContext::clear_chunks() {
    for (auto& chunk : m_chunks) {
        chunk.m_data = nullptr;
        chunk.m_size = 0;
        chunk.m_pts = 0;
    }
    m_chunks.clear();
}

void DecoderContext::clear_bitstream() {
    m_stream_data.reset();
    m_stream_size = 0;
}

void DecoderContext::find_chunks() {
    if (!m_stream_data || m_stream_size == 0) {
        throw std::runtime_error("No stream data available");
    }
    if (m_stream_size <= 5) {
        throw std::runtime_error("Stream data too small");
    }

    uint8_t* data = m_stream_data.get();
    size_t chunk_start = 0;

    for (size_t i = 4; i <= m_stream_size - 5; ++i) {
        if (data[i] == 0x00 && data[i + 1] == 0x00 &&
            data[i + 2] == 0x00 && data[i + 3] == 0x01) {
            uint8_t frame_type = (*(data + i + 4) >> 1) & 0x3f;
            if (frame_type <= 1) {
                DataChunk chunk;
                chunk.m_data = data + chunk_start;
                chunk.m_size = i - chunk_start;
                chunk.m_pts = 0;
                m_chunks.push_back(chunk);
                chunk_start = i;
            }
        }
    }

    DataChunk last_chunk;
    last_chunk.m_data = data + chunk_start;
    last_chunk.m_size = m_stream_size - chunk_start;
    last_chunk.m_pts = 0;
    m_chunks.push_back(last_chunk);
}

void DecoderContext::init(int device_id) {
    init_device_count();
    if (device_id < 0 || device_id >= c_device_count) {
        throw std::runtime_error("Invalid device_id");
    }
    m_device_id = device_id;
    create_parser();
    m_parsed_chunks = 0;
    m_decoding_frames = 0;
    m_decoded_frames = 0;
}

size_t DecoderContext::get_available_chunks() {
    return m_chunks.size();
}

bool DecoderContext::is_decoder_initialized() {
    return m_decoder != nullptr;
}

size_t DecoderContext::get_parsed_chunks() {
    return m_parsed_chunks;
}

size_t DecoderContext::get_decoding_frames() {
    return m_decoding_frames;
}

size_t DecoderContext::get_decoded_frames() {
    return m_decoded_frames;
}

bool DecoderContext::get_source_empty() {
    return m_source_empty;
}

void DecoderContext::set_source_empty(bool value) {
    m_source_empty = value;
}

void DecoderContext::load_bitstream(const std::string& full_path) {
    std::lock_guard<std::mutex> guard(m_mutex);

    if (!m_chunks.empty()) {
        clear_chunks();
    }

    std::ifstream fl(full_path, std::ios::binary | std::ios::ate);
    if (!fl.is_open()) {
        throw std::runtime_error("Failed to open bitstream file: " + full_path);
    }

    m_stream_size = static_cast<size_t>(fl.tellg());
    if (m_stream_size <= 5) {
        throw std::runtime_error("Bitstream too small (NAL Unit beginning 0x00000001 + frame_type)");
    }

    fl.seekg(0, std::ios::beg);

    if (m_stream_data) {
        clear_bitstream();
    }

    m_stream_data = std::shared_ptr<uint8_t>(new uint8_t[m_stream_size], std::default_delete<uint8_t[]>());
    fl.read(reinterpret_cast<char*>(m_stream_data.get()), m_stream_size);

    find_chunks();
    m_source_empty = true;

    while (!is_decoder_initialized()) {
        parse_next_chunk();
    }
}

void DecoderContext::push_chunk(void* data, size_t size, int64_t pts) {
    DataChunk chunk;
    chunk.m_data = static_cast<uint8_t*>(data);
    chunk.m_size = size;
    chunk.m_pts = pts;
    m_chunks.push_back(chunk);
}

bool DecoderContext::parse_next_chunk() {
    if (m_chunks.empty()) {
        return false;
    }

    DataChunk chunk = m_chunks.front();
    m_chunks.pop_front();

    RocdecSourceDataPacket data_packet = {};
    data_packet.payload = chunk.m_data;
    data_packet.payload_size = static_cast<uint32_t>(chunk.m_size);
    data_packet.pts = static_cast<RocdecTimeStamp>(chunk.m_pts);
    data_packet.flags = static_cast<uint32_t>(m_source_empty && m_chunks.empty()) * ROCDEC_PKT_ENDOFSTREAM;

    m_parsed_chunks++;

    rocDecStatus status = rocDecParseVideoData(m_parser, &data_packet);
    if (status != ROCDEC_SUCCESS) {
        throw std::runtime_error("rocDecParseVideoData failed");
    }

    return true;
}

void DecoderContext::push_output_callback(DecoderCallbackFunc callback_func, void* call_data) {
    m_decoder_callbacks.emplace_back(callback_func, call_data);
}

void DecoderContext::remove_output_callback(DecoderCallbackFunc callback_func) {
    m_decoder_callbacks.erase(
        std::remove_if(m_decoder_callbacks.begin(), m_decoder_callbacks.end(),
            [callback_func](const std::pair<DecoderCallbackFunc, void*>& p) {
                return p.first == callback_func;
            }),
        m_decoder_callbacks.end());
}

std::pair<DecoderCallbackFunc, void*> DecoderContext::pop_output_callback() {
    auto last = m_decoder_callbacks.back();
    m_decoder_callbacks.pop_back();
    return last;
}

void DecoderContext::lock(hipStream_t hip_stream) {
    if (m_locked) {
        throw std::runtime_error("DecoderContext is already locked");
    }
    m_guard = std::make_unique<std::lock_guard<std::mutex>>(m_mutex);
    m_locked = true;
    m_hip_stream = hip_stream;
}

void DecoderContext::unlock() {
    if (!m_locked) {
        throw std::runtime_error("DecoderContext is not locked");
    }
    m_hip_stream = nullptr;
    m_locked = false;
    m_guard.reset();
}

bool DecoderContext::is_locked() {
    return m_locked;
}

bool DecoderContext::has_tasks() {
    return !m_chunks.empty() || m_decoding_frames != 0;
}
