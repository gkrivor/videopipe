#include "model_yolo.hpp"
#include "model_yolo_dict.hpp"
#include "csc_kernel.hpp"
#include <stdexcept>
#include <algorithm>
#include <cstring>
#include <numeric>

#define MODEL_INPUT_WIDTH 640
#define MODEL_INPUT_HEIGHT 640
#define MODEL_OUTPUT_LEN 8400

ModelYolo::ModelYolo() = default;

ModelYolo::~ModelYolo() {
    stop();
    for (auto& batch : m_batch_pool) {
        if (batch->m_input_data) {
            hipFree(batch->m_input_data);
        }
        if (batch->m_output_data) {
            hipFree(batch->m_output_data);
        }
    }
}

void* ModelYolo::allocate_input() {
    void* ptr = nullptr;
    hipError_t err = hipMalloc(&ptr, m_batch_size * 3 * MODEL_INPUT_WIDTH * MODEL_INPUT_HEIGHT * sizeof(float));
    if (err != hipSuccess) {
        throw std::runtime_error("hipMalloc failed for input allocation");
    }
    return ptr;
}

void* ModelYolo::allocate_output() {
    void* ptr = nullptr;
    hipError_t err = hipMalloc(&ptr, m_batch_size * MODEL_OUTPUT_LEN * (yolo_classes.size() + 4) * sizeof(float));
    if (err != hipSuccess) {
        throw std::runtime_error("hipMalloc failed for output allocation");
    }
    return ptr;
}

void ModelYolo::init_inputs() {
    for (uint8_t i = 0; i < m_actual_thread_count; ++i) {
        auto batch = std::make_shared<ModelInferenceDataYolo>();
        batch->m_input_data = allocate_input();
        batch->m_completed.resize(m_batch_size, false);
        batch->m_user_data.resize(m_batch_size, nullptr);
        m_batch_pool.push_back(batch);
    }
}

void ModelYolo::init_outputs() {
    for (auto& batch : m_batch_pool) {
        batch->m_output_data = allocate_output();
    }
}

void ModelYolo::pre_process(ModelScheduler* scheduler, migraphx::program* program, void* inference_data_ptr) {
    (void)scheduler;
    (void)program;
    (void)inference_data_ptr;
}

float ModelYolo::iou_compute(const ModelYoloDetection& detection1, const ModelYoloDetection& detection2) {
    float x1 = std::max(detection1.m_x, detection2.m_x);
    float y1 = std::max(detection1.m_y, detection2.m_y);
    float x2 = std::min(detection1.m_right, detection2.m_right);
    float y2 = std::min(detection1.m_bottom, detection2.m_bottom);

    float intersection = std::max(0.0f, x2 - x1) * std::max(0.0f, y2 - y1);
    float area1 = detection1.m_width * detection1.m_height;
    float area2 = detection2.m_width * detection2.m_height;
    float union_area = area1 + area2 - intersection;

    if (union_area <= 0.0f) return 0.0f;
    return intersection / union_area;
}

void ModelYolo::non_max_suppression(std::vector<ModelYoloDetection>& detections_all,
                                     std::vector<ModelYoloDetection>& detections) {
    std::sort(detections_all.begin(), detections_all.end(),
        [](const ModelYoloDetection& a, const ModelYoloDetection& b) {
            return a.m_score > b.m_score;
        });

    for (auto& detection_src : detections_all) {
        bool keep = true;
        for (auto& detection_dst : detections) {
            if (detection_src.m_class_id == detection_dst.m_class_id &&
                iou_compute(detection_src, detection_dst) >= m_iou_threshold) {
                keep = false;
                break;
            }
        }
        if (keep) {
            detections.push_back(detection_src);
        }
    }
}

void ModelYolo::extract_detections(float* batch_output, std::vector<ModelYoloDetection>& detections) {
    if (!batch_output) {
        throw std::runtime_error("batch_output is nullptr");
    }

    detections.clear();
    std::vector<ModelYoloDetection> detections_all;
    size_t num_classes = yolo_classes.size();

    for (int ch = 0; ch < MODEL_OUTPUT_LEN; ++ch) {
        ModelYoloDetection detection;
        float max_score = 0.0f;
        uint16_t max_class_id = 0;

        for (size_t cls = 4; cls < num_classes + 4; ++cls) {
            float score = batch_output[cls * MODEL_OUTPUT_LEN + ch];
            if (score > max_score) {
                max_score = score;
                max_class_id = static_cast<uint16_t>(cls - 4);
            }
        }

        detection.m_score = max_score;
        detection.m_class_id = max_class_id;

        float cx = batch_output[0 * MODEL_OUTPUT_LEN + ch];
        float cy = batch_output[1 * MODEL_OUTPUT_LEN + ch];
        detection.m_width = batch_output[2 * MODEL_OUTPUT_LEN + ch];
        detection.m_height = batch_output[3 * MODEL_OUTPUT_LEN + ch];
        detection.m_x = cx - detection.m_width / 2.0f;
        detection.m_y = cy - detection.m_height / 2.0f;
        detection.m_right = cx + detection.m_width / 2.0f;
        detection.m_bottom = cy + detection.m_height / 2.0f;

        if (detection.m_score > m_threshold) {
            detections_all.push_back(detection);
        }
    }

    non_max_suppression(detections_all, detections);
}

void ModelYolo::post_process(ModelCallback& callback_data, void* inference_data_ptr) {
    auto& inference_data = *static_cast<ModelInferenceDataYolo*>(inference_data_ptr);

    size_t output_size = m_batch_size * MODEL_OUTPUT_LEN * (yolo_classes.size() + 4) * sizeof(float);
    auto* output_data = new float[m_batch_size * MODEL_OUTPUT_LEN * (yolo_classes.size() + 4)];

    hipError_t err = hipMemcpy(output_data, inference_data.m_output_data, output_size, hipMemcpyDeviceToHost);
    if (err != hipSuccess) {
        delete[] output_data;
        throw std::runtime_error("hipMemcpy failed in post_process");
    }

    auto batch_detections_ptr = std::make_shared<std::vector<std::vector<ModelYoloDetection>>>();
    batch_detections_ptr->resize(inference_data.m_size);

    size_t stride = MODEL_OUTPUT_LEN * (yolo_classes.size() + 4);
    for (uint16_t batch_index = 0; batch_index < inference_data.m_size; ++batch_index) {
        extract_detections(output_data + batch_index * stride, (*batch_detections_ptr)[batch_index]);
    }

    callback_data.m_model_data = batch_detections_ptr;

    // The batch is reset in release_batch() under the scheduler lock; leaving
    // m_size/m_completed intact here so post_process can rely on m_size.
    delete[] output_data;
}

void* ModelYolo::get_available_batch() {
    lock();
    ModelInferenceDataYolo* found = nullptr;
    for (auto it = m_batch_available.begin(); it != m_batch_available.end(); ++it) {
        ModelInferenceDataYolo* batch = *it;
        if (batch->m_in_flight) {
            continue;
        }
        uint16_t size = batch->m_size;
        bool filled_completed = true;
        for (uint16_t i = 0; i < size; ++i) {
            if (!batch->m_completed[i]) {
                filled_completed = false;
                break;
            }
        }
        // A full batch is always ready; when draining (end-of-stream) a
        // partially filled batch is flushed so the last frames still run.
        bool ready = filled_completed &&
            (size == static_cast<uint16_t>(m_batch_size) || (m_draining && size > 0));
        if (ready) {
            batch->m_in_flight = true;
            ++m_inflight_count;
            m_batch_available.erase(it);
            found = batch;
            break;
        }
    }
    unlock();
    return found;
}

void ModelYolo::release_batch(void* inference_data_ptr) {
    lock();
    auto* batch = static_cast<ModelInferenceDataYolo*>(inference_data_ptr);
    batch->m_size = 0;
    std::fill(batch->m_completed.begin(), batch->m_completed.end(), false);
    batch->m_in_flight = false;
    if (m_inflight_count > 0) {
        --m_inflight_count;
    }
    unlock();
}

void ModelYolo::do_inference(ModelScheduler* scheduler, migraphx::program* program, void* inference_data_ptr) {
    (void)scheduler;
    auto& inference_data = *static_cast<ModelInferenceDataYolo*>(inference_data_ptr);

    auto parameter_shapes = program->get_parameter_shapes();
    migraphx::program_parameters program_parameters;
    program_parameters.add("main:#output_0",
        migraphx::argument(parameter_shapes["main:#output_0"], inference_data.m_output_data));
    program_parameters.add("images",
        migraphx::argument(parameter_shapes["images"], inference_data.m_input_data));
    program->eval(program_parameters);
}

void ModelYolo::warm_up(migraphx::program* program) {
    if (m_batch_pool.empty()) {
        throw std::runtime_error("Batch pool is empty");
    }
    do_inference(this, program, m_batch_pool[0].get());
}

void ModelYolo::decoder_callback(DecoderCallback& cb, void* call_data) {
    auto& model_scheduler = *static_cast<ModelYolo*>(call_data);
    hipStream_t hip_stream = static_cast<hipStream_t>(cb.m_hip_stream);
    uint16_t batch_index = 0;
    auto* batch_data = static_cast<ModelInferenceDataYolo*>(model_scheduler.lock_input(batch_index));
    batch_data->m_user_data[batch_index] = cb.m_user_data;

    Nv12ToResizedRGB(
        static_cast<uint8_t*>(cb.m_dev_mem_ptr[0]),
        static_cast<int>(cb.m_pitch[0]),
        static_cast<uint8_t*>(cb.m_dev_mem_ptr[1]),
        static_cast<int>(cb.m_pitch[1]),
        static_cast<float*>(batch_data->m_input_data) + batch_index * 3 * MODEL_INPUT_WIDTH * MODEL_INPUT_HEIGHT,
        static_cast<int>(cb.m_frame_width),
        static_cast<int>(cb.m_frame_height),
        MODEL_INPUT_WIDTH,
        MODEL_INPUT_HEIGHT,
        hip_stream);

    model_scheduler.unlock_input(batch_data, batch_index);
    hipStreamSynchronize(hip_stream);
    model_scheduler.process_input();
}

void ModelYolo::set_threshold(float threshold) { m_threshold = threshold; }
float ModelYolo::get_threshold() { return m_threshold; }
void ModelYolo::set_iou_threshold(float iou_threshold) { m_iou_threshold = iou_threshold; }
float ModelYolo::get_iou_threshold() { return m_iou_threshold; }
int ModelYolo::get_channels() { return 3; }
int ModelYolo::get_width() { return MODEL_INPUT_WIDTH; }
int ModelYolo::get_height() { return MODEL_INPUT_HEIGHT; }
int ModelYolo::get_output_size() { return MODEL_OUTPUT_LEN; }

std::string ModelYolo::get_name_by_id(size_t id) {
    if (id > 79) {
        throw std::runtime_error("Invalid id: out of range 0..79");
    }
    return yolo_classes.at(id);
}

void* ModelYolo::lock_input(uint16_t& batch_index) {
    lock();
    ModelInferenceDataYolo* found = nullptr;

    // Prefer the batch currently being filled (available and not yet full).
    for (auto* batch : m_batch_available) {
        if (!batch->m_in_flight && batch->m_size < static_cast<uint16_t>(m_batch_size)) {
            found = batch;
            break;
        }
    }

    // Otherwise reuse an idle pooled batch (reset, size 0, not in flight and
    // therefore not present in m_batch_available) and start filling it.
    if (!found) {
        for (auto& batch : m_batch_pool) {
            if (!batch->m_in_flight && batch->m_size == 0) {
                found = batch.get();
                m_batch_available.push_back(found);
                break;
            }
        }
    }

    // No batch free to fill: grow the pool.
    if (!found) {
        auto new_batch = std::make_shared<ModelInferenceDataYolo>();
        new_batch->m_input_data = allocate_input();
        new_batch->m_output_data = allocate_output();
        new_batch->m_completed.resize(m_batch_size, false);
        new_batch->m_user_data.resize(m_batch_size, nullptr);
        new_batch->m_size = 0;
        m_batch_pool.push_back(new_batch);
        m_batch_available.push_back(new_batch.get());
        found = new_batch.get();
    }

    batch_index = found->m_size;
    found->m_size++;
    unlock();
    return found;
}

void ModelYolo::unlock_input(void* batch, uint16_t batch_index) {
    lock();
    auto& inference_data = *static_cast<ModelInferenceDataYolo*>(batch);
    inference_data.m_completed[batch_index] = true;
    unlock();
}

bool ModelYolo::has_tasks() {
    lock();
    bool result = (m_inflight_count > 0) || !m_batch_available.empty();
    unlock();
    return result;
}
