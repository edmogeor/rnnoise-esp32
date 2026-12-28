// Times the denoiser on noise. Choose an ESP32-S3 board, and turn on PSRAM if it has any.
#include <rnnoise.h>

static float frame[480];  // 10 ms of 48 kHz mono, scaled to +-32768

void setup() {
  Serial.begin(115200);
  delay(1000);
  const size_t internal = heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
  const size_t psram = heap_caps_get_free_size(MALLOC_CAP_SPIRAM);
  DenoiseState *state = rnnoise_create(NULL);
  if (!state) {
    Serial.println("Not enough memory");
    return;
  }
  Serial.printf("heap used: %u bytes internal, %u PSRAM\n",
                unsigned(internal - heap_caps_get_free_size(MALLOC_CAP_INTERNAL)),
                unsigned(psram - heap_caps_get_free_size(MALLOC_CAP_SPIRAM)));
  uint32_t total = 0, worst = 0;
  for (int i = 0; i < 300; ++i) {
    for (float &sample : frame) sample = random(-3000, 3000);
    const uint32_t start = micros();
    rnnoise_process_frame(state, frame, frame);
    const uint32_t taken = micros() - start;
    total += taken;
    worst = max(worst, taken);
  }
  rnnoise_destroy(state);
  Serial.printf("each 10 ms frame took %lu us on average, %lu us at worst\ndone\n",
                (unsigned long)(total / 300), (unsigned long)worst);
}

void loop() {}
