#include "decode_scheduler.hpp"
#include "decoder_context.hpp"
#include <stdexcept>
#include <thread>
#include <condition_variable>

struct DecodeThread {
    std::thread m_thread;
    DecodeScheduler* m_scheduler = nullptr;
    std::mutex m_mutex;
    std::condition_variable m_cv;
    bool m_ready = false;
    bool m_stop = false;
    hipStream_t m_hip_stream = nullptr;
};

DecodeScheduler::DecodeScheduler() = default;

DecodeScheduler::~DecodeScheduler() {
    stop();

    for (auto* dt : m_thread_pool) {
        if (dt->m_thread.joinable()) {
            dt->m_thread.join();
        }
        if (dt->m_hip_stream) {
            hipStreamDestroy(dt->m_hip_stream);
        }
        delete dt;
    }
    m_thread_pool.clear();

    for (auto* decoder : m_decoders) {
        delete decoder;
    }
    m_decoders.clear();
}

void DecodeScheduler::thread_func(DecodeThread* descriptor) {
    {
        std::unique_lock<std::mutex> lock(descriptor->m_mutex);
        descriptor->m_cv.wait(lock, [descriptor] { return descriptor->m_ready || descriptor->m_stop; });
    }

    size_t offset = 0;

    while (!descriptor->m_stop) {
        DecoderContext* decoder_context = nullptr;
        {
            std::lock_guard<std::mutex> lock(m_decoders_mutex);
            decoder_context = get_next_decoder(offset);
            if (decoder_context) {
                decoder_context->lock(descriptor->m_hip_stream);
            }
        }

        if (decoder_context) {
            decoder_context->parse_next_chunk();
            decoder_context->unlock();
        } else {
            std::unique_lock<std::mutex> lock(descriptor->m_mutex);
            descriptor->m_cv.wait(lock, [descriptor] { return descriptor->m_ready || descriptor->m_stop; });
            descriptor->m_ready = false;
        }
    }
}

DecoderContext* DecodeScheduler::get_next_decoder(size_t& offset) {
    if (m_decoders.empty()) {
        offset = 0;
        return nullptr;
    }

    size_t size = m_decoders.size();
    for (size_t i = 0; i < size; ++i) {
        size_t idx = (offset + i) % size;
        auto* ctx = m_decoders[idx];
        if (!ctx->is_locked() && ctx->get_available_chunks() > 0) {
            offset = idx + 1;
            return ctx;
        }
    }

    offset = 0;
    return nullptr;
}

void DecodeScheduler::init(uint8_t thread_count, int device_id) {
    if (!m_decoders.empty() || !m_thread_pool.empty()) {
        throw std::runtime_error("Scheduler already initialized");
    }

    uint8_t actual_count = thread_count < MIN_DECODER_THREAD_COUNT
                               ? MIN_DECODER_THREAD_COUNT
                               : thread_count;

    m_device_id = device_id;

    for (uint8_t i = 0; i < actual_count; ++i) {
        auto* dt = new DecodeThread();
        dt->m_scheduler = this;

        hipError_t err = hipStreamCreateWithFlags(&dt->m_hip_stream, 0);
        if (err != hipSuccess) {
            delete dt;
            throw std::runtime_error("hipStreamCreateWithFlags failed");
        }

        dt->m_thread = std::thread(&DecodeScheduler::thread_func, this, dt);
        m_thread_pool.push_back(dt);
    }
}

void DecodeScheduler::set_device_id(int device_id) {
    m_device_id = device_id;
}

int DecodeScheduler::get_device_id() {
    return m_device_id;
}

DecoderContext* DecodeScheduler::create_decoder(const std::string& full_path, uint16_t count) {
    std::lock_guard<std::mutex> lock(m_decoders_mutex);

    DecoderContext* first_decoder = nullptr;
    for (uint16_t i = 0; i < count; ++i) {
        auto* ctx = new DecoderContext();
        ctx->init(m_device_id);
        ctx->load_bitstream(full_path);
        m_decoders.push_back(ctx);
        if (i == 0) {
            first_decoder = ctx;
        }
    }

    return first_decoder;
}

void DecodeScheduler::run() {
    if (m_thread_pool.empty()) {
        throw std::runtime_error("Thread pool is empty");
    }
    if (m_decoders.empty()) {
        throw std::runtime_error("No decoders available");
    }

    for (auto* dt : m_thread_pool) {
        {
            std::lock_guard<std::mutex> lock(dt->m_mutex);
            dt->m_ready = true;
        }
        dt->m_cv.notify_one();
    }
}

void DecodeScheduler::stop() {
    for (auto* dt : m_thread_pool) {
        {
            std::lock_guard<std::mutex> lock(dt->m_mutex);
            dt->m_stop = true;
        }
        dt->m_cv.notify_one();
    }
}

bool DecodeScheduler::has_tasks() {
    for (auto* decoder : m_decoders) {
        // has_tasks() also accounts for frames still being decoded/displayed,
        // not just queued chunks, so callers don't tear down while frames are
        // still in flight to the model.
        if (decoder->has_tasks()) {
            return true;
        }
    }
    return false;
}
