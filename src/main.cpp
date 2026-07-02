#include <thread>
#include <chrono>
#include "decode_scheduler.hpp"
#include "decoder_context.hpp"
#include <iostream>
#include <cstdint>
#include <map>
#include <mutex>
#include <vector>
#include <hip/hip_runtime.h>
#include "model_resnet18.hpp"
#include "model_callback.hpp"
#include "model_yolo.hpp"

#ifndef PERF_COUNTERS

// Aggregates detections across the whole run. inference_done() is invoked from
// multiple model worker threads, so all access is guarded by m_mutex.
struct DetectionStats {
    std::mutex m_mutex;
    std::map<uint16_t, uint64_t> m_count_by_class;   // class id -> total detections
};

DetectionStats g_stats;

void print_detection_stats() {
    std::lock_guard<std::mutex> guard(g_stats.m_mutex);

    std::cout << "\n===== Detection statistics =====\n";
    for (const auto& [class_id, count] : g_stats.m_count_by_class) {
        std::cout << ModelYolo::get_name_by_id(class_id)
                  << ": " << count << " detection(s)\n";
    }
    std::cout << "================================\n";
}
void decoding_done(DecoderCallback& decoder_callback, void* call_data) {
    (void)call_data;
    std::cout << "decoder_context: " << decoder_callback.m_decoder_context << std::endl;
    std::cout << "hip_stream: " << decoder_callback.m_hip_stream << std::endl;
    std::cout << "decode_index: " << decoder_callback.m_decode_index << std::endl;
    std::cout << "display_index: " << decoder_callback.m_display_index << std::endl;
    std::cout << "dev_mem_ptr: " << decoder_callback.m_dev_mem_ptr[0] << ", "
              << decoder_callback.m_dev_mem_ptr[1] << ", "
              << decoder_callback.m_dev_mem_ptr[2] << std::endl;
    std::cout << "pitch: " << decoder_callback.m_pitch[0] << ", "
              << decoder_callback.m_pitch[1] << ", "
              << decoder_callback.m_pitch[2] << std::endl;
    std::cout << "frame_width: " << decoder_callback.m_frame_width << std::endl;
    std::cout << "frame_height: " << decoder_callback.m_frame_height << std::endl;
    std::cout << "stop: " << decoder_callback.m_stop << std::endl;
    std::cout << "user_data: " << decoder_callback.m_user_data << std::endl;
}

void inference_done(ModelCallback& model_callback, void* call_data) {
    (void)call_data;

    // For ModelYolo, m_model_data holds one detection list per frame in the batch.
    auto* batch_detections = reinterpret_cast<
        std::vector<std::vector<ModelYoloDetection>>*>(model_callback.m_model_data.get());
    if (!batch_detections) {
        return;
    }

    std::lock_guard<std::mutex> guard(g_stats.m_mutex);
    for (const auto& detections : *batch_detections) {
        for (const auto& d : detections) {
            g_stats.m_count_by_class[d.m_class_id]++;
        }
    }
}

int main() {
    DecodeScheduler decode_scheduler;
    ModelYolo model;

    model.set_target_device("gpu");
    model.push_output_callback(inference_done, nullptr);
    model.init(4, "yolo8n4b.onnx", 4);

    decode_scheduler.init(2);

    for (int i = 0; i < 5; ++i) {
        DecoderContext* ctx = decode_scheduler.create_decoder("test_video.h265");
        ctx->push_output_callback(decoding_done, nullptr);
        ctx->push_output_callback(ModelYolo::decoder_callback, &model);
    }

    decode_scheduler.run();

    // Wait until decoding is fully finished, then tell the model to flush any
    // partially filled tail batch, and finally wait for inference to drain.
    bool draining = false;
    while (true) {
        bool decode_busy = decode_scheduler.has_tasks();
        if (!decode_busy && !draining) {
            model.drain();
            draining = true;
        }
        if (!decode_busy && draining && !model.has_tasks()) {
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }

    std::cout << "Everything is done" << std::endl;

    print_detection_stats();

    return 0;
}
#else

size_t data_size = ModelResnet18::get_channels() * ModelResnet18::get_width() * ModelResnet18::get_height();
size_t yolo8n_data_size = ModelYolo::get_channels() * ModelYolo::get_width() * ModelYolo::get_height();

std::chrono::milliseconds c_timestamp{0};
std::atomic<int> c_fps{0};
std::atomic<int> c_ips{0};
std::atomic<int> count_ips{0};

void decoding_done(DecoderCallback& callback, void* call_data)
{
    std::cout << "Decoding done " << c_fps << "\n";
    c_fps++;

    auto current_time = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()
    );
    
    if ((current_time - c_timestamp).count() > 1000) {
        c_timestamp = current_time;
        std::cout << "FPS: " << c_fps << std::endl;
        std::cout << "IPS: " << c_ips << std::endl;
        c_ips = 0;
        c_fps = 0;
    }
}

void inference_done(ModelCallback& callback, void* call_data)
{
    std::cout << "Inference done " << c_ips << "\n";
    auto batch_detections = reinterpret_cast<std::vector<std::vector<ModelYoloDetection>>*>(callback.m_model_data.get());

    c_ips += batch_detections->size();

    auto current_time = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()
    );
    
    if ((current_time - c_timestamp).count() > 1000) {
        c_timestamp = current_time;
        std::cout << "FPS: " << c_fps << std::endl;
        std::cout << "IPS: " << c_ips << std::endl;
        c_ips = 0;
        c_fps = 0;
    }
    return;

    count_ips++;
    std::cout << count_ips << ". Batch count: " << batch_detections->size() << std::endl;

    for(size_t batch_index = 0; batch_index < batch_detections->size(); ++batch_index) {
        auto& detections = (*batch_detections)[batch_index];
        std::cout << "Detections count: " << detections.size() << std::endl;
        for(size_t idx = 0; idx < detections.size(); ++idx) {
            auto& detection = detections[idx];
            std::cout << idx << ".\n";
            std::cout << "\tCategory: " << ModelYolo::get_name_by_id(detection.m_class_id) << " (" << detection.m_score << ")" << std::endl;
            std::cout << "\tBBox: [" << detection.m_x << ", " << detection.m_y << ", " << detection.m_right << ", " << detection.m_bottom << std::endl;
        }
    }
}

int main() {
    DecodeScheduler decode_scheduler;
    ModelYolo model;

    model.set_target_device("gpu");
    model.push_output_callback(inference_done, nullptr);
    model.init(4, "yolo8n4b.onnx", 4);

    std::cout << "Waiting for model initialization...";
    while (!model.is_ready()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    std::cout << " Done.\n";
    
    decode_scheduler.init(4);
    
    for (int i = 0; i < 5; ++i) {
        auto decoder = decode_scheduler.create_decoder("test_video.h265");
        decoder->push_output_callback(&decoding_done, nullptr);
        decoder->push_output_callback(&ModelYolo::decoder_callback, &model);
    }
    
    auto current_time = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()
    );

    decode_scheduler.run();

    while (decode_scheduler.has_tasks())
        std::this_thread::sleep_for(std::chrono::milliseconds(1));

    std::this_thread::sleep_for(std::chrono::milliseconds(1000));

    auto spent_time = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()
    ) - current_time;

    std::cout << "\n\n\n\nDone\n";
    
    return 0;
}

#endif