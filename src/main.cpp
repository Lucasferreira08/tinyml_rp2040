/*
 * TinyML for RP2040 - Palmer Penguins
 */

#include <stdio.h>
#include "pico/stdlib.h"

#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/tflite_bridge/micro_error_reporter.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "model_data.h"

// Globals
const int kTensorArenaSize = 2048;
uint8_t tensor_arena[kTensorArenaSize];

// SCALING PARAMETERS (Will be populated after training)
// Default values (approximate) - TO BE REPLACED
float MEAN[] = { 44.103008f, 17.161278f, 201.000000f, 4214.755639f };
float SCALE[] = { 5.394747f, 1.976812f, 13.889738f, 806.401104f };

void normalize(float* input, float* output, int count) {
    for (int i = 0; i < count; i++) {
        output[i] = (input[i] - MEAN[i]) / SCALE[i];
    }
}

int main() {
    stdio_init_all();
    sleep_ms(2000); // Wait for USB serial
    
    printf("RP2040 TinyML - Palmer Penguins\n");

    // 1. Load Model
    const tflite::Model* model = tflite::GetModel(g_model_data);
    if (model->version() != TFLITE_SCHEMA_VERSION) {
        printf("Model version mismatch!\n");
        return 1;
    }

    // 2. Resolver
    static tflite::MicroMutableOpResolver<5> resolver;
    resolver.AddFullyConnected();
    resolver.AddSoftmax();

    // 3. Error Reporter
    static tflite::MicroErrorReporter error_reporter;

    // 4. Interpreter
    static tflite::MicroInterpreter interpreter(
        model, resolver, tensor_arena, kTensorArenaSize
    );

    // 5. Allocate Tensors
    TfLiteStatus allocate_status = interpreter.AllocateTensors();
    if (allocate_status != kTfLiteOk) {
        printf("AllocateTensors failed!\n");
        return 1;
    }

    // 6. Get Pointers
    TfLiteTensor* input = interpreter.input(0);
    TfLiteTensor* output = interpreter.output(0);

    // Test Data (Example: Gentoo Penguin)
    // Bill Length: 46.1, Bill Depth: 13.2, Flipper: 211, Mass: 4500
    // Expected Result: Class 2 (Gentoo)
    float raw_features[] = { 46.1f, 13.2f, 211.0f, 4500.0f };
    
    printf("Raw Input: %.2f, %.2f, %.2f, %.2f\n", 
           raw_features[0], raw_features[1], raw_features[2], raw_features[3]);


    // 7. Run Inference Loop
    while (true) {
        // Preprocess (Normalize) - MUST be done inside the loop
        // simply because the interpreter might overwrite input memory arena
        normalize(raw_features, input->data.f, 4);

        TfLiteStatus invoke_status = interpreter.Invoke();
        if (invoke_status != kTfLiteOk) {
            printf("Invoke failed!\n");
            return 1;
        }

        // Print Output Probabilities
        // printf("Prediction: ");
        float max_prob = 0.0f;
        int best_class = -1;
        for (int i = 0; i < 3; i++) {
            float prob = output->data.f[i];
            // printf("Class %d: %.4f  ", i, prob);
            if (prob > max_prob) {
                max_prob = prob;
                best_class = i;
            }
        }
        printf("Prediction: Adelie: %.2f | Chinstrap: %.2f | Gentoo: %.2f -> Result: Class %d\n", 
               output->data.f[0], output->data.f[1], output->data.f[2], best_class);

        sleep_ms(1000);
    }

    return 0;
}
