#ifndef MODEL_YOLO_HPP
#define MODEL_YOLO_HPP

#include "model_scheduler.hpp"
#include <vector>
#include <memory>

struct ModelYoloDetection {
    uint16_t m_class_id = 0;
    float m_score = 0.0f;
    float m_x = 0.0f;
    float m_y = 0.0f;
    float m_right = 0.0f;
    float m_bottom = 0.0f;
    float m_width = 0.0f;
    float m_height = 0.0f;
};

struct ModelInferenceDataYolo {
    void* m_input_data = nullptr;
    void* m_output_data = nullptr;
    std::vector<std::shared_ptr<void>> m_user_data;
    uint16_t m_size = 0;
    std::vector<bool> m_completed;
    bool m_in_flight = false;
};

class ModelYolo : public ModelScheduler {
private:
    // m_batch_pool owns every batch (for reuse and cleanup). m_batch_available
    // holds raw pointers to batches that are currently accepting frames or are
    // full and awaiting a worker; batches handed to a worker are marked
    // m_in_flight and removed from this list until released.
    std::vector<std::shared_ptr<ModelInferenceDataYolo>> m_batch_pool;
    std::vector<ModelInferenceDataYolo*> m_batch_available;
    float m_threshold = 0.25f;
    float m_iou_threshold = 0.45f;

    void* allocate_input();
    void* allocate_output();

protected:
    void init_inputs() override;
    void init_outputs() override;
    void pre_process(ModelScheduler* scheduler, migraphx::program* program, void* inference_data_ptr) override;
    float iou_compute(const ModelYoloDetection& detection1, const ModelYoloDetection& detection2);
    void non_max_suppression(std::vector<ModelYoloDetection>& detections_all,
                             std::vector<ModelYoloDetection>& detections);
    void extract_detections(float* batch_output, std::vector<ModelYoloDetection>& detections);
    void post_process(ModelCallback& callback_data, void* inference_data_ptr) override;
    void* get_available_batch() override;
    void do_inference(ModelScheduler* scheduler, migraphx::program* program, void* inference_data_ptr) override;
    void release_batch(void* inference_data_ptr) override;
    void warm_up(migraphx::program* program) override;

public:
    ModelYolo();
    ~ModelYolo() override;

    static void decoder_callback(DecoderCallback& cb, void* call_data);
    void set_threshold(float threshold);
    float get_threshold();
    void set_iou_threshold(float iou_threshold);
    float get_iou_threshold();
    static int get_channels();
    static int get_width();
    static int get_height();
    static int get_output_size();
    static std::string get_name_by_id(size_t id);

    void* lock_input(uint16_t& batch_index) override;
    void unlock_input(void* batch, uint16_t batch_index) override;
    bool has_tasks() override;
};

#endif // MODEL_YOLO_HPP
