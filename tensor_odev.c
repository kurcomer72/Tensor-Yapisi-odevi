#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>

// --- TİP TANIMLAMALARI ---
typedef enum {
    T_FLOAT32 = 0,
    T_FLOAT16 = 1, // Half-precision simülasyonu
    T_INT8    = 2  // Quantized (Nicemlenmiş)
} TensorType;

// Bellek Verimliliği için Union: Aynı adres, farklı yorumlama
typedef union {
    float* f32;
    uint16_t* f16;
    int8_t* i8;
} TensorData;

typedef struct {
    uint32_t   rows;
    uint32_t   cols;
    TensorType type;
    TensorData data;
    float      scale;     // Quantization için ölçek faktörü
    int8_t     zero_point;// Quantization için kayma noktası
} Tensor;

// --- FONKSİYONLAR ---

// 1. Tensor Oluşturma (Memory Management)
Tensor* create_tensor(uint32_t r, uint32_t c, TensorType type) {
    Tensor* t = (Tensor*)malloc(sizeof(Tensor));
    if (!t) return NULL;

    t->rows = r;
    t->cols = c;
    t->type = type;
    t->scale = 1.0f;     // Default scale
    t->zero_point = 0;   // Default zero point

    size_t element_count = r * c;
    size_t size = 0;

    // Tip bazlı dinamik bellek ayırma
    if (type == T_FLOAT32)      size = element_count * sizeof(float);
    else if (type == T_FLOAT16) size = element_count * sizeof(uint16_t);
    else if (type == T_INT8)    size = element_count * sizeof(int8_t);

    t->data.f32 = malloc(size); // Union sayesinde tek bir atama yeterli
    return t;
}

// 2. Quantization (F32 -> INT8 Dönüşümü)
// Bu işlem RAM kullanımını %75 azaltır!
void quantize(Tensor* source, Tensor* target) {
    if (source->type != T_FLOAT32 || target->type != T_INT8) return;
    
    // Basit bir scale bulma (Örnek: max değeri 127'ye haritala)
    float max_val = 0;
    for (uint32_t i = 0; i < source->rows * source->cols; i++) {
        if (fabs(source->data.f32[i]) > max_val) max_val = fabs(source->data.f32[i]);
    }
    
    target->scale = max_val / 127.0f;

    for (uint32_t i = 0; i < source->rows * source->cols; i++) {
        target->data.i8[i] = (int8_t)(source->data.f32[i] / target->scale);
    }
    printf("[Sistem]: Quantization tamamlandi. Bellek tasarrufu saglandi.\n");
}

// 3. Basit Bir Yapay Zeka İşlemi: Dot Product
// Gömülü sistemlerde bu "Nöron" hesaplamasıdır.
float dot_product(Tensor* a, Tensor* b) {
    if (a->rows != b->rows || a->cols != b->cols) return 0.0f;

    float result = 0.0f;
    for (uint32_t i = 0; i < a->rows * a->cols; i++) {
        if (a->type == T_FLOAT32) {
            result += a->data.f32[i] * b->data.f32[i];
        } else if (a->type == T_INT8) {
            // Quantized veriyi çarparken scale ile geri genişletiyoruz (Dequantize)
            result += (a->data.i8[i] * a->scale) * (b->data.i8[i] * b->scale);
        }
    }
    return result;
}

// 4. Tensörü Yazdır (Demo için)
void print_tensor(Tensor* t, const char* label) {
    printf("--- %s (%s) ---\n", label, (t->type == 0 ? "F32" : "INT8"));
    for (uint32_t i = 0; i < t->rows * t->cols; i++) {
        if (t->type == T_FLOAT32) printf("%.2f ", t->data.f32[i]);
        else printf("%d ", t->data.i8[i]);
    }
    printf("\n\n");
}

// 5. Belleği Serbest Bırak (Sızıntıları Önle)
void free_tensor(Tensor* t) {
    if (t) {
        free(t->data.f32);
        free(t);
    }
}

// --- ANA UYGULAMA ---
int main() {
    printf("--- TinyML Dinamik Tensor Uygulamasi Baslatiliyor ---\n\n");

    // 1. Adım: Ham model ağırlıklarını oluştur (Float32)
    Tensor* weights_f32 = create_tensor(1, 4, T_FLOAT32);
    weights_f32->data.f32[0] = 0.85f;
    weights_f32->data.f32[1] = -0.45f;
    weights_f32->data.f32[2] = 1.20f;
    weights_f32->data.f32[3] = 0.10f;
    print_tensor(weights_f32, "Ham Agirliklar (F32)");

    // 2. Adım: Bellek kısıtlı olduğu için INT8'e sıkıştır (Quantization)
    Tensor* weights_i8 = create_tensor(1, 4, T_INT8);
    quantize(weights_f32, weights_i8);
    print_tensor(weights_i8, "Sikistirilmis Agirliklar (INT8)");

    // 3. Adım: Bir tahmin simülasyonu yap
    Tensor* input = create_tensor(1, 4, T_FLOAT32);
    input->data.f32[0] = 1.0f; input->data.f32[1] = 0.5f;
    input->data.f32[2] = -0.2f; input->data.f32[3] = 0.8f;

    float output = dot_product(weights_i8, input); // Sıkıştırılmış veriyle işlem yapıyoruz
    printf("Model Tahmin Sonucu (Dot Product): %.4f\n", output);

    // Temizlik
    free_tensor(weights_f32);
    free_tensor(weights_i8);
    free_tensor(input);

    return 0;
}
