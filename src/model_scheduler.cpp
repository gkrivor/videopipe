#include "model_scheduler.hpp"
#include <stdexcept>
#include <thread>
#include <chrono>
#include <condition_variable>
#include <filesystem>
#include <algorithm>

struct ModelThread {
    std::thread m_thread;
    ModelScheduler* m_scheduler = nullptr;
    migraphx::program* m_program = nullptr;
    std::mutex m_mutex;
    std::condition_variable m_cv;
    bool m_ready = false;
    bool m_stop = false;
};

ModelScheduler::ModelScheduler() = default;

ModelScheduler::~ModelScheduler() {
    stop();

    for (auto* mt : m_thread_pool) {
        if (mt->m_thread.joinable()) {
            mt->m_thread.join();
        }
        delete mt->m_program;
        delete mt;
    }
    m_thread_pool.clear();
}

std::string ModelScheduler::get_cache_path() {
    return m_model_path + "." + m_target_device + ".cache";
}

void ModelScheduler::init_model() {
    std::string cache_path = get_cache_path();
    if (!std::filesystem::exists(cache_path)) {
        migraphx::onnx_options model_options;
        migraphx::program onnx_program = migraphx::parse_onnx(m_model_path.c_str(), model_options);
        migraphx::compile_options compile_options;
        if (m_target_device == "gpu") {
            compile_options.set_offload_copy(false);
        }
        onnx_program.compile(migraphx::target(m_target_device.c_str()), compile_options);
        migraphx::save(onnx_program, cache_path.c_str());
    }
    init_inputs();
    init_outputs();
}

void ModelScheduler::thread_func(ModelThread* descriptor) {
    migraphx::program onnx_program;
    {
        std::lock_guard<std::mutex> lock(descriptor->m_mutex);
        descriptor->m_stop = false;
        onnx_program = migraphx::load(descriptor->m_scheduler->get_cache_path().c_str());
        warm_up(&onnx_program);
    }
    descriptor->m_ready = true;

    while (!descriptor->m_stop) {
        void* batch_data = get_available_batch();
        if (batch_data != nullptr) {
            // Once a batch is acquired it is marked in-flight; always run it to
            // completion and release it so it is not stranded (which would keep
            // has_tasks() true forever).
            pre_process(this, &onnx_program, batch_data);
            do_inference(this, &onnx_program, batch_data);

            ModelCallback model_callback_data;
            post_process(model_callback_data, batch_data);

            for (auto& [callback_func, call_data] : m_model_callbacks) {
                callback_func(model_callback_data, call_data);
                if (model_callback_data.m_stop) break;
            }

            release_batch(batch_data);
        } else {
            // Wait for new input, but time out so we re-poll: this flushes the
            // tail batch after drain() and is robust to missed notifications.
            std::unique_lock<std::mutex> lock(descriptor->m_mutex);
            descriptor->m_cv.wait_for(lock, std::chrono::milliseconds(2),
                [descriptor] { return descriptor->m_ready || descriptor->m_stop; });
            descriptor->m_ready = false;
        }
    }
}

void ModelScheduler::stop() {
    for (auto* mt : m_thread_pool) {
        {
            std::lock_guard<std::mutex> lock(mt->m_mutex);
            mt->m_stop = true;
        }
        mt->m_cv.notify_one();
    }

    for (auto* mt : m_thread_pool) {
        if (mt->m_thread.joinable()) {
            mt->m_thread.join();
        }
    }
}

void ModelScheduler::init(uint8_t thread_count, const std::string& model_path, size_t batch_size, int device_id) {
    if (!m_thread_pool.empty()) {
        throw std::runtime_error("Thread pool is not empty");
    }
    if (batch_size < 1) {
        throw std::runtime_error("Batch size must be at least 1");
    }
    if (!std::filesystem::exists(model_path)) {
        throw std::runtime_error("Model path does not exist: " + model_path);
    }

    uint8_t actual_count = thread_count < MIN_MODEL_THREAD_COUNT
                               ? MIN_MODEL_THREAD_COUNT
                               : thread_count;

    m_device_id = device_id;
    m_model_path = model_path;
    m_batch_size = batch_size;
    m_actual_thread_count = actual_count;

    init_model();

    for (uint8_t i = 0; i < actual_count; ++i) {
        auto* mt = new ModelThread();
        mt->m_scheduler = this;
        mt->m_program = new migraphx::program(migraphx::load(get_cache_path().c_str()));
        mt->m_thread = std::thread(&ModelScheduler::thread_func, this, mt);
        m_thread_pool.push_back(mt);
    }
}

void ModelScheduler::decoder_callback(DecoderCallback& cb, void* call_data) {
    (void)cb;
    (void)call_data;
}

void ModelScheduler::clear_cache() {
    std::string cache_path = get_cache_path();
    if (std::filesystem::exists(cache_path)) {
        std::filesystem::remove(cache_path);
    }
}

void ModelScheduler::set_device_id(int device_id) {
    m_device_id = device_id;
}

int ModelScheduler::get_device_id() {
    return m_device_id;
}

void ModelScheduler::set_target_device(const std::string& target_device) {
    m_target_device = target_device;
}

std::string ModelScheduler::get_target_device() {
    return m_target_device;
}

void ModelScheduler::push_output_callback(ModelCallbackFunc callback_func, void* call_data) {
    m_model_callbacks.emplace_back(callback_func, call_data);
}

void ModelScheduler::remove_output_callback(ModelCallbackFunc callback_func) {
    m_model_callbacks.erase(
        std::remove_if(m_model_callbacks.begin(), m_model_callbacks.end(),
            [callback_func](const std::pair<ModelCallbackFunc, void*>& p) {
                return p.first == callback_func;
            }),
        m_model_callbacks.end());
}

std::pair<ModelCallbackFunc, void*> ModelScheduler::pop_output_callback() {
    auto last = m_model_callbacks.back();
    m_model_callbacks.pop_back();
    return last;
}

void ModelScheduler::lock() {
    // Blocks until the mutex is acquired. lock()/unlock() are called
    // concurrently from decoder-callback threads (lock_input/unlock_input) and
    // model worker threads (get_available_batch), so contention is expected and
    // must serialize rather than abort. m_locked is only tracked (under the
    // mutex) for is_locked() reporting.
    m_guard = std::make_unique<std::lock_guard<std::mutex>>(m_mutex);
    m_locked = true;
}

void ModelScheduler::unlock() {
    if (!m_locked) {
        throw std::runtime_error("ModelScheduler is not locked");
    }
    m_locked = false;
    m_guard.reset();
}

bool ModelScheduler::is_locked() {
    return m_locked;
}

void ModelScheduler::drain() {
    lock();
    m_draining = true;
    unlock();
    process_input();
}

void ModelScheduler::process_input() {
    for (auto* mt : m_thread_pool) {
        {
            std::lock_guard<std::mutex> lock(mt->m_mutex);
            mt->m_ready = true;
        }
        mt->m_cv.notify_one();
    }
}

bool ModelScheduler::is_ready() {
    for (auto* mt : m_thread_pool) {
        if (!mt->m_ready) {
            return false;
        }
    }
    return true;
}
