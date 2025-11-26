#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <string.h>
#include <time.h>
#include <emmintrin.h>  // SSE2
#include <smmintrin.h>  // SSE4.1
#include <omp.h>        // OpenMP para paralelización

// Macros para memoria alineada multiplataforma
#ifdef _MSC_VER
    // MSVC en Windows
    #include <malloc.h>
    #define aligned_alloc_portable(alignment, size) _aligned_malloc(size, alignment)
    #define aligned_free_portable(ptr) _aligned_free(ptr)
#else
    // GCC/MinGW/Clang - usar aligned_alloc estándar C11 o memalign
    #define aligned_alloc_portable(alignment, size) aligned_alloc(alignment, size)
    #define aligned_free_portable(ptr) free(ptr)
#endif

// --- Configuration [cite: 275, 277, 288] ---
#define VOCAB_SIZE 256        // Byte-level tokenization
#define HIDDEN_DIM 512        // Model width
#define N_LAYERS 4            // Number of layers
#define SEQ_LEN 512           // Sequence length for BPTT (reduced for testing)
#define POPULATION_SIZE 128   // Number of perturbations per step
#define BATCH_SIZE 8          // Parallel streams
#define FIXED_POINT 4         // 4 bits for fractional part
#define SIGMA_SHIFT 4         // Noise scale (bitwise shift)
#define UPDATE_THRESHOLD 160  // Votes needed to flip a weight [cite: 1023]
#define MAX_VAL 127
#define MIN_VAL -127

// Derived Constants for Optimization
#define MAX_MATRIX_DIM (HIDDEN_DIM * 4) // Largest dimension (MLP expansion)
#define MAX_POP_PAIRS (POPULATION_SIZE / 2)

// --- Lookup Tables [cite: 998-1000] ---
int32_t EXP2_TABLE[256];

// --- Data Structure ---
typedef struct {
    uint8_t *data;
    long length;
} Dataset;

// --- Recurrent State ---
typedef struct {
    int8_t h[N_LAYERS][HIDDEN_DIM];
} RecurrentState;

// --- Model Parameters Struct ---
typedef struct {
    int8_t embedding[VOCAB_SIZE * HIDDEN_DIM];
    int8_t gru_weights[N_LAYERS][4][HIDDEN_DIM * HIDDEN_DIM];
    int8_t gru_biases[N_LAYERS][2][HIDDEN_DIM]; // 0: bf, 1: bh
    int8_t mlp_weights[N_LAYERS][2][HIDDEN_DIM * (HIDDEN_DIM * 4)]; // 0: Expand, 1: Project
    int8_t head[HIDDEN_DIM * VOCAB_SIZE];
    int8_t ln_weights[N_LAYERS][2][HIDDEN_DIM]; // 0: LN1, 1: LN2
    int8_t ln_out[HIDDEN_DIM];
} EggModel;

// --- Helper Functions ---

// Forward Declaration
int32_t compute_loss(int8_t *logits, uint8_t target);

void init_tables() {
    for(int i=0; i<256; i++) 
        EXP2_TABLE[i] = (int32_t)(pow(2.0, (double)i / (1 << FIXED_POINT)) * (1 << FIXED_POINT));
}

int8_t clipped_add(int32_t a, int32_t b) {
    int32_t res = a + b;
    if (res > MAX_VAL) return MAX_VAL;
    if (res < MIN_VAL) return MIN_VAL;
    return (int8_t)res;
}

// Simple RNG helpers for scalar usage
static inline uint32_t xorshift32(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static inline int8_t gen_noise_val(uint32_t *rng) {
    uint32_t r = xorshift32(rng);
    return (int8_t)((r & 1 ? 1 : -1) * ((r >> 1) & 31));
}

// SSE2 Noise Generation (x86)
// Generates int8 values roughly following the distribution
// Replicates logic: sign * value
static inline void gen_noise_vector_sse(uint32_t *rng, int8_t *out, int count) {
    for (int i = 0; i < count; i += 16) {
        // Generate random bits using xorshift32
        // Simple scalar generation is sufficient for this use case
        for (int j = 0; j < 16; j++) {
             if(i+j < count) out[i+j] = gen_noise_val(rng);
        }
    }
}

// --- The Core "Rank-1 Perturbed Matrix Mul" (SSE2 Optimized for x86) ---
void matmul_perturbed(
    const int8_t *in, const int8_t *w, int8_t *out, 
    int rows, int cols, 
    uint32_t layer_seed, int noise_sign,
    int shift
) {
    // 1. Generate Noise Vectors A and B
    // Usar buffers estáticos para evitar problemas con VLA
    static int8_t A[MAX_MATRIX_DIM];
    static int8_t B[MAX_MATRIX_DIM];
    
    uint32_t rng = layer_seed;
    gen_noise_vector_sse(&rng, A, rows);
    gen_noise_vector_sse(&rng, B, cols);

    // 2. Compute xB (Projection onto B)
    int32_t xB = 0;
    // Vectorize dot product in * B using SSE2
    __m128i acc_v = _mm_setzero_si128();
    int i = 0;
    for (; i <= cols - 16; i += 16) {
        __m128i in_v = _mm_loadu_si128((__m128i*)&in[i]);
        __m128i b_v = _mm_loadu_si128((__m128i*)&B[i]);
        
        // SSE2 no tiene multiplicación directa int8x16, usar unpack y maddubs o hacerlo manual
        // Convertir a int16 y multiplicar
        __m128i in_lo = _mm_srai_epi16(_mm_unpacklo_epi8(in_v, in_v), 8);
        __m128i in_hi = _mm_srai_epi16(_mm_unpackhi_epi8(in_v, in_v), 8);
        __m128i b_lo = _mm_srai_epi16(_mm_unpacklo_epi8(b_v, b_v), 8);
        __m128i b_hi = _mm_srai_epi16(_mm_unpackhi_epi8(b_v, b_v), 8);
        
        __m128i mul_lo = _mm_madd_epi16(in_lo, b_lo);
        __m128i mul_hi = _mm_madd_epi16(in_hi, b_hi);
        
        acc_v = _mm_add_epi32(acc_v, mul_lo);
        acc_v = _mm_add_epi32(acc_v, mul_hi);
    }
    // Horizontal sum of acc_v (4 x int32)
    __m128i sum_tmp = _mm_add_epi32(acc_v, _mm_srli_si128(acc_v, 8));
    sum_tmp = _mm_add_epi32(sum_tmp, _mm_srli_si128(sum_tmp, 4));
    xB = _mm_cvtsi128_si32(sum_tmp);
    
    // Remainder
    for (; i < cols; i++) {
        xB += (int32_t)in[i] * (int32_t)B[i];
    }

    // 3. Compute Result
    // xW + noise_sign * (xB * A)
    // We iterate over rows (out_dim), computing dot product of in * W[row]
    
    for(int r=0; r<rows; r++) {
        int32_t acc = 0;
        __m128i row_acc_v = _mm_setzero_si128();
        
        const int8_t *w_row = &w[r * cols];
        
        int c = 0;
        for (; c <= cols - 16; c += 16) {
            __m128i in_v = _mm_loadu_si128((__m128i*)&in[c]);
            __m128i w_v = _mm_loadu_si128((__m128i*)&w_row[c]);
            
            __m128i in_lo = _mm_srai_epi16(_mm_unpacklo_epi8(in_v, in_v), 8);
            __m128i in_hi = _mm_srai_epi16(_mm_unpackhi_epi8(in_v, in_v), 8);
            __m128i w_lo = _mm_srai_epi16(_mm_unpacklo_epi8(w_v, w_v), 8);
            __m128i w_hi = _mm_srai_epi16(_mm_unpackhi_epi8(w_v, w_v), 8);
            
            __m128i mul_lo = _mm_madd_epi16(in_lo, w_lo);
            __m128i mul_hi = _mm_madd_epi16(in_hi, w_hi);
            
            row_acc_v = _mm_add_epi32(row_acc_v, mul_lo);
            row_acc_v = _mm_add_epi32(row_acc_v, mul_hi);
        }
        // Horizontal sum
        __m128i sum_tmp = _mm_add_epi32(row_acc_v, _mm_srli_si128(row_acc_v, 8));
        sum_tmp = _mm_add_epi32(sum_tmp, _mm_srli_si128(sum_tmp, 4));
        acc = _mm_cvtsi128_si32(sum_tmp);
        
        for (; c < cols; c++) {
            acc += (int32_t)in[c] * (int32_t)w_row[c];
        }

        if (noise_sign != 0) {
            int32_t noise = (xB * (int32_t)A[r]) * noise_sign;
            acc += (noise >> (FIXED_POINT + SIGMA_SHIFT));
        }
        
        int32_t res = acc >> shift;
        if(res > MAX_VAL) out[r] = MAX_VAL;
        else if(res < MIN_VAL) out[r] = MIN_VAL;
        else out[r] = (int8_t)res;
    }
}

// --- Layer Norm (SSE2 for x86) ---
void egg_ln(const int8_t *x, const int8_t *w, int8_t *out) {
    int32_t sum = 0;
    // SSE2 Sum Abs
    __m128i sum_v = _mm_setzero_si128();
    int i = 0;
    for(; i <= HIDDEN_DIM - 16; i+=16) {
        __m128i xv = _mm_loadu_si128((__m128i*)&x[i]);
        
        // Valor absoluto con SSE2: abs(x) = max(x, -x)
        __m128i neg_xv = _mm_sub_epi8(_mm_setzero_si128(), xv);
        __m128i abs_xv = _mm_max_epu8(xv, neg_xv);  // Tratar como unsigned para max
        
        // Convertir a 16-bit y sumar
        __m128i zeros = _mm_setzero_si128();
        __m128i abs_lo = _mm_unpacklo_epi8(abs_xv, zeros);
        __m128i abs_hi = _mm_unpackhi_epi8(abs_xv, zeros);
        
        // Sumar pairs para obtener int32
        __m128i sum_lo = _mm_madd_epi16(abs_lo, _mm_set1_epi16(1));
        __m128i sum_hi = _mm_madd_epi16(abs_hi, _mm_set1_epi16(1));
        
        sum_v = _mm_add_epi32(sum_v, sum_lo);
        sum_v = _mm_add_epi32(sum_v, sum_hi);
    }
    // Horizontal sum
    __m128i sum_tmp = _mm_add_epi32(sum_v, _mm_srli_si128(sum_v, 8));
    sum_tmp = _mm_add_epi32(sum_tmp, _mm_srli_si128(sum_tmp, 4));
    sum = _mm_cvtsi128_si32(sum_tmp);
    
    for(; i<HIDDEN_DIM; i++) sum += abs(x[i]);

    if(sum == 0) sum = 1;
    int32_t mean = sum / HIDDEN_DIM;
    if(mean == 0) mean = 1;
    
    // Vectorize normalization
    for(i=0; i < HIDDEN_DIM; i++) {
        int32_t val = ((int32_t)x[i] * w[i]) / mean;
        if(val > MAX_VAL) out[i] = MAX_VAL;
        else if(val < MIN_VAL) out[i] = MIN_VAL;
        else out[i] = (int8_t)val;
    }
}

// --- Forward Pass (With Noise Injection) [cite: 915] ---
void forward_pass(
    EggModel *model, 
    const uint8_t *inputs, 
    const uint8_t *targets,
    int seq_len, 
    int8_t *logits_out, 
    int32_t *accumulated_loss,
    uint32_t step_seed, 
    int noise_sign,
    RecurrentState *rnn_state
) {
    int8_t x[HIDDEN_DIM], residual[HIDDEN_DIM];
    int8_t buf1[HIDDEN_DIM * 4], buf2[HIDDEN_DIM];
    
    // If no state provided, use a temporary zeroed one (stateless mode)
    RecurrentState local_state;
    if (!rnn_state) {
        memset(&local_state, 0, sizeof(local_state));
        rnn_state = &local_state;
    }
    
    if(accumulated_loss) *accumulated_loss = 0;

    for(int t=0; t<seq_len; t++) {
        // Embedding
        memcpy(x, &model->embedding[inputs[t] * HIDDEN_DIM], HIDDEN_DIM);

        // Layers
        for(int l=0; l<N_LAYERS; l++) {
            uint32_t l_seed = step_seed + (l * 100);

            // -- GRU --
            memcpy(residual, x, HIDDEN_DIM);
            egg_ln(x, model->ln_weights[l][0], x);

            matmul_perturbed(x, model->gru_weights[l][0], buf1, HIDDEN_DIM, HIDDEN_DIM, l_seed+1, noise_sign, 8);
            matmul_perturbed(rnn_state->h[l], model->gru_weights[l][1], buf2, HIDDEN_DIM, HIDDEN_DIM, l_seed+2, noise_sign, 8);
            
            int8_t ft[HIDDEN_DIM];
            for(int i=0; i<HIDDEN_DIM; i++) ft[i] = clipped_add(clipped_add(buf1[i], buf2[i]), model->gru_biases[l][0][i]);

            int8_t gated_past[HIDDEN_DIM];
            for(int i=0; i<HIDDEN_DIM; i++) gated_past[i] = (int8_t)(((int32_t)(ft[i] + 127) * rnn_state->h[l][i]) >> 8);

            matmul_perturbed(x, model->gru_weights[l][2], buf1, HIDDEN_DIM, HIDDEN_DIM, l_seed+3, noise_sign, 8);
            matmul_perturbed(gated_past, model->gru_weights[l][3], buf2, HIDDEN_DIM, HIDDEN_DIM, l_seed+4, noise_sign, 8);
            
            int8_t ht[HIDDEN_DIM];
            for(int i=0; i<HIDDEN_DIM; i++) ht[i] = clipped_add(clipped_add(buf1[i], buf2[i]), model->gru_biases[l][1][i]);

            // State Update
            for(int i=0; i<HIDDEN_DIM; i++) {
                int32_t update = ((int32_t)(ft[i] + 127) * (ht[i] - rnn_state->h[l][i])) >> 8;
                rnn_state->h[l][i] = clipped_add(rnn_state->h[l][i], update);
                x[i] = rnn_state->h[l][i]; // Output is new state
            }
            
            // Residual Add
            for(int i=0; i<HIDDEN_DIM; i++) x[i] = clipped_add(x[i], residual[i]);

            // -- MLP --
            memcpy(residual, x, HIDDEN_DIM);
            egg_ln(x, model->ln_weights[l][1], x);
            
            // Expand: Hidden -> 4*Hidden
            // Cols = HIDDEN_DIM (256). Sqrt(256)=16. Shift = 4+4=8.
            matmul_perturbed(x, model->mlp_weights[l][0], buf1, HIDDEN_DIM * 4, HIDDEN_DIM, l_seed+5, noise_sign, 8);
            
            // Project: 4*Hidden -> Hidden
            // Cols = HIDDEN_DIM*4 (1024). Sqrt(1024)=32. Shift = 4+5=9.
            matmul_perturbed(buf1, model->mlp_weights[l][1], x, HIDDEN_DIM, HIDDEN_DIM * 4, l_seed+6, noise_sign, 9);

            for(int i=0; i<HIDDEN_DIM; i++) x[i] = clipped_add(x[i], residual[i]);
        }

        // Final Head
        egg_ln(x, model->ln_out, x);
        matmul_perturbed(x, model->head, logits_out, VOCAB_SIZE, HIDDEN_DIM, step_seed+999, noise_sign, 8);
        
        if(targets && accumulated_loss) {
            *accumulated_loss += compute_loss(logits_out, targets[t]);
        }
    }
}

// --- Helper for Loss Calculation ---
static inline int get_msb(uint32_t n) {
    int pos = 0;
    if (n >= 1<<16) { n >>= 16; pos += 16; }
    if (n >= 1<<8)  { n >>= 8;  pos += 8; }
    if (n >= 1<<4)  { n >>= 4;  pos += 4; }
    if (n >= 1<<2)  { n >>= 2;  pos += 2; }
    if (n >= 1<<1)  {           pos += 1; }
    return pos;
}

int32_t log2_fixed(int32_t x) {
    if (x <= 0) return 0;
    int k = get_msb(x);
    int32_t fraction;
    if (k >= 4) {
        fraction = (x - (1 << k)) >> (k - 4);
    } else {
        fraction = (x - (1 << k)) << (4 - k);
    }
    return (k << 4) + fraction - 64;
}

int32_t compute_loss(int8_t *logits, uint8_t target) {
    int32_t sum_exp = 0;
    for(int i=0; i<VOCAB_SIZE; i++) {
        int idx = (int32_t)logits[i] + 128;
        sum_exp += EXP2_TABLE[idx < 0 ? 0 : (idx > 255 ? 255 : idx)];
    }
    int32_t log_sum = log2_fixed(sum_exp);
    int32_t target_logit = (int32_t)logits[target] + 128;
    return log_sum - target_logit;
}

void update_matrix(
    int8_t *W, int rows, int cols, 
    uint32_t seed, 
    const int *fitnesses, 
    int pop_size
) {
    // Optimized "Inverted Loop" Strategy:
    // 1. Pre-compute and transpose noise vectors into compact buffers.
    // 2. Single pass over weights to compute votes (dot product over population) and update.
    // This eliminates the large 'votes' memset and repeated sweeps.

    // Transposed buffers: [index][population_pair_index]
    // A_T stores A * f directly.
    static int8_t A_T[MAX_MATRIX_DIM][MAX_POP_PAIRS] __attribute__((aligned(16)));
    static int8_t B_T[MAX_MATRIX_DIM][MAX_POP_PAIRS] __attribute__((aligned(16)));
    
    int pairs = pop_size / 2;
    if (pairs > MAX_POP_PAIRS) pairs = MAX_POP_PAIRS;

    // 1. Pre-compute Noise and Transpose
    for(int p=0; p<pairs; p++) {
        int f = fitnesses[p];
        uint32_t rng = seed + p;

        int8_t A_temp[MAX_MATRIX_DIM];
        int8_t B_temp[MAX_MATRIX_DIM];
        
        gen_noise_vector_sse(&rng, A_temp, rows);
        gen_noise_vector_sse(&rng, B_temp, cols);

        if (f == 0) {
            for(int r=0; r<rows; r++) A_T[r][p] = 0;
        } else {
            for(int r=0; r<rows; r++) A_T[r][p] = (int8_t)(A_temp[r] * f);
            for(int c=0; c<cols; c++) B_T[c][p] = B_temp[c];
        }
    }

    // 2. Compute Votes and Update Weights (Single Pass)
    for(int r=0; r<rows; r++) {
        int8_t *w_row = &W[r * cols];
        int8_t *a_ptr = A_T[r];

        for(int c=0; c<cols; c++) {
            int8_t *b_ptr = B_T[c];
            
            // Vectorized dot product across population pairs (SSE2)
            __m128i acc_v = _mm_setzero_si128();
            
            // Process in blocks of 16 (SSE2 int8x16)
            // Assumption: pairs is a multiple of 16 or we handle tail roughly. 
            // For now, assuming POPULATION_SIZE is multiple of 32.
            for(int p=0; p <= pairs - 16; p += 16) {
                __m128i va = _mm_loadu_si128((__m128i*)&a_ptr[p]);
                __m128i vb = _mm_loadu_si128((__m128i*)&b_ptr[p]);
                
                // Multiplicación int8 -> int16 con SSE2
                __m128i va_lo = _mm_srai_epi16(_mm_unpacklo_epi8(va, va), 8);
                __m128i va_hi = _mm_srai_epi16(_mm_unpackhi_epi8(va, va), 8);
                __m128i vb_lo = _mm_srai_epi16(_mm_unpacklo_epi8(vb, vb), 8);
                __m128i vb_hi = _mm_srai_epi16(_mm_unpackhi_epi8(vb, vb), 8);
                
                __m128i prod1 = _mm_madd_epi16(va_lo, vb_lo);
                __m128i prod2 = _mm_madd_epi16(va_hi, vb_hi);
                
                acc_v = _mm_add_epi32(acc_v, prod1);
                acc_v = _mm_add_epi32(acc_v, prod2);
            }
            // Handle remaining pairs if any (scalar fallback or smaller vector)
            // Since MAX_POP_PAIRS comes from POPULATION_SIZE, let's keep it simple.
            // The original logic was fixed 32. This loop handles N*16.

            // Horizontal sum of acc_v
            __m128i sum_tmp = _mm_add_epi32(acc_v, _mm_srli_si128(acc_v, 8));
            sum_tmp = _mm_add_epi32(sum_tmp, _mm_srli_si128(sum_tmp, 4));
            int32_t vote = _mm_cvtsi128_si32(sum_tmp);

            // Scalar loop for remainder not needed if we ensure population size is aligned,
            // but for safety:
            for(int p = (pairs & ~15); p < pairs; p++) {
                vote += (int32_t)a_ptr[p] * (int32_t)b_ptr[p];
            }

            // Apply Update
            if(vote > UPDATE_THRESHOLD && w_row[c] < MAX_VAL) w_row[c]++;
            else if(vote < -UPDATE_THRESHOLD && w_row[c] > MIN_VAL) w_row[c]--;
        }
    }
}

// --- Sampling Helper ---
#define COLOR_GREEN "\033[32m"
#define COLOR_CYAN  "\033[36m"
#define COLOR_RESET "\033[0m"

int sample_logits(int8_t *logits) {
    int32_t probs[VOCAB_SIZE];
    int32_t sum = 0;
    for(int i=0; i<VOCAB_SIZE; i++) {
        int idx = (int32_t)logits[i] + 128;
        idx = idx < 0 ? 0 : (idx > 255 ? 255 : idx);
        probs[i] = EXP2_TABLE[idx];
        sum += probs[i];
    }
    if(sum == 0) return 0;
    int32_t r = rand() % sum;
    int32_t acc = 0;
    for(int i=0; i<VOCAB_SIZE; i++) {
        acc += probs[i];
        if(r < acc) return i;
    }
    return VOCAB_SIZE - 1;
}

void sample_model(EggModel *model, const uint8_t *seed_text, int seed_len, int gen_len) {
    int8_t logits[VOCAB_SIZE];
    RecurrentState state;
    memset(&state, 0, sizeof(state));

    printf(COLOR_GREEN);
    int input_token = 0;
    
    for(int t=0; t < seed_len + gen_len; t++) {
        if (t < seed_len) {
            input_token = seed_text[t];
            if(input_token >= 32 && input_token <= 126) printf("%c", input_token);
            else printf(".");
        } else {
            if (t == seed_len) printf(COLOR_CYAN);
            if(input_token >= 32 && input_token <= 126) printf("%c", input_token);
            else printf(".");
        }

        // Infer Only - No Noise
        forward_pass(model, (uint8_t*)&input_token, NULL, 1, logits, NULL, 0, 0, &state);
        // Note: forward_pass handles state update internally for seq_len=1
        
        if (t >= seed_len - 1) {
            input_token = sample_logits(logits);
        }
    }
    printf(COLOR_RESET "\n");
}

Dataset load_data(const char *filename) {
    FILE *f = fopen(filename, "rb");
    if(!f) { printf("Error: Create 'input.txt' first.\n"); exit(1); }
    fseek(f, 0, SEEK_END);
    long len = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *data = (uint8_t*)malloc(len);
    fread(data, 1, len, f);
    fclose(f);
    return (Dataset){data, len};
}

int main() {
    srand(time(NULL));
    init_tables();
    
    // Configurar OpenMP para evitar sobrecarga
    int num_threads = omp_get_max_threads();
    if (num_threads > 8) num_threads = 8;  // Limitar a 8 threads
    omp_set_num_threads(num_threads);
    printf("Using %d OpenMP threads\n", num_threads);
    
    Dataset ds = load_data("input.txt");
    printf("Loaded dataset: %ld bytes\n", ds.length);

    EggModel *model;
    // Usar macro multiplataforma para memoria alineada
    model = (EggModel*)aligned_alloc_portable(16, sizeof(EggModel));
    memset(model, 0, sizeof(EggModel));

    uint32_t init_rng = 42;
    for(int i=0; i<VOCAB_SIZE*HIDDEN_DIM; i++) model->embedding[i] = gen_noise_val(&init_rng);
    for(int i=0; i<HIDDEN_DIM*VOCAB_SIZE; i++) model->head[i] = gen_noise_val(&init_rng);
    
    for(int l=0; l<N_LAYERS; l++) {
        for(int g=0; g<4; g++) {
            for(int i=0; i<HIDDEN_DIM*HIDDEN_DIM; i++) {
                model->gru_weights[l][g][i] = gen_noise_val(&init_rng);
            }
        }
        for(int m=0; m<2; m++) {
             // Utilize the full allocated space: HIDDEN * (HIDDEN * 4)
             for(int i=0; i<HIDDEN_DIM*(HIDDEN_DIM*4); i++) {
                 model->mlp_weights[l][m][i] = gen_noise_val(&init_rng);
             }
        }
    }

    for(int l=0; l<N_LAYERS; l++) {
        for(int i=0; i<HIDDEN_DIM; i++) model->ln_weights[l][0][i] = 16;
        for(int i=0; i<HIDDEN_DIM; i++) model->ln_weights[l][1][i] = 16;
        for(int i=0; i<HIDDEN_DIM; i++) model->ln_out[i] = 16;
    }

    int *pair_fitnesses = (int*)malloc((POPULATION_SIZE/2) * sizeof(int));
    int8_t *logits = (int8_t*)malloc(VOCAB_SIZE);
    
    // Persistent States - usar macro multiplataforma
    RecurrentState *pop_states = (RecurrentState*)aligned_alloc_portable(16, POPULATION_SIZE * sizeof(RecurrentState));
    RecurrentState main_state;
    memset(pop_states, 0, POPULATION_SIZE * sizeof(RecurrentState));
    memset(&main_state, 0, sizeof(RecurrentState));

    printf("Starting EGGROLL Training (Stateful + Optimized)...\n");
    
    // Windows: usar clock() en lugar de clock_gettime
    clock_t start_time = clock();
    long total_tokens = 0;
    long max_steps = (ds.length - 1) / SEQ_LEN;

    for(long step=0; step < max_steps; step++) {
        // Use a more robust seed mixing to avoid correlations if time(NULL) doesn't change
        uint32_t step_seed = (uint32_t)time(NULL) ^ (step * 0x9e3779b9);
        int start_idx = step * SEQ_LEN;
        
        if(step % 10 == 0) {
            sample_model(model, &ds.data[start_idx], 30, 30);
            
            int32_t loss_val = 0;
            forward_pass(model, &ds.data[start_idx], &ds.data[start_idx+1], SEQ_LEN, logits, &loss_val, step_seed, 0, &main_state);
            
            // Windows: calcular tiempo con clock()
            clock_t current_time = clock();
            double elapsed_sec = (double)(current_time - start_time) / CLOCKS_PER_SEC;
            double tps = (elapsed_sec > 0) ? (double)total_tokens / elapsed_sec : 0.0;
            // Loss is accumulated fixed point. Divide by SEQ_LEN to get average per token, then by 2^FIXED_POINT
            printf("Step %ld/%ld | Loss: %.4f | Tok/s: %.2f\n", step, max_steps, (double)loss_val / (SEQ_LEN * (1 << FIXED_POINT)), tps);
            fflush(stdout);  // Forzar salida inmediata
        }
        
        // Debug: mostrar progreso antes del parallel for
        if(step % 10 == 0) printf("Starting parallel population evaluation...\n");

        // OpenMP parallel for (reemplaza dispatch_apply de macOS)
        #pragma omp parallel for schedule(dynamic) private(p_idx)
        for(int p_idx = 0; p_idx < POPULATION_SIZE / 2; p_idx++) {
            uint32_t p_seed = step_seed + (uint32_t)p_idx;
            int8_t local_logits[VOCAB_SIZE];
            int32_t loss_pos = 0, loss_neg = 0;
            
            // Multi-stream: Distribute pairs across the dataset
            long stride = ds.length / (POPULATION_SIZE / 2);
            long stream_idx = (start_idx + (p_idx * stride)) % (ds.length - SEQ_LEN);

            forward_pass(model, &ds.data[stream_idx], &ds.data[stream_idx+1], SEQ_LEN, local_logits, &loss_pos, p_seed, 1, &pop_states[p_idx*2]);
            forward_pass(model, &ds.data[stream_idx], &ds.data[stream_idx+1], SEQ_LEN, local_logits, &loss_neg, p_seed, -1, &pop_states[p_idx*2+1]);

            if (loss_pos < loss_neg) pair_fitnesses[p_idx] = 1;
            else if (loss_neg < loss_pos) pair_fitnesses[p_idx] = -1;
            else pair_fitnesses[p_idx] = 0;
        }
        
        // Debug: confirmar que terminó el parallel for
        if(step % 10 == 0) {
            printf("Population evaluation complete. Updating weights...\n");
            fflush(stdout);
        }

        for(int l=0; l<N_LAYERS; l++) {
            uint32_t l_seed = step_seed + (l * 100);
            update_matrix(model->gru_weights[l][0], HIDDEN_DIM, HIDDEN_DIM, l_seed+1, pair_fitnesses, POPULATION_SIZE);
            update_matrix(model->gru_weights[l][1], HIDDEN_DIM, HIDDEN_DIM, l_seed+2, pair_fitnesses, POPULATION_SIZE);
            update_matrix(model->gru_weights[l][2], HIDDEN_DIM, HIDDEN_DIM, l_seed+3, pair_fitnesses, POPULATION_SIZE);
            update_matrix(model->gru_weights[l][3], HIDDEN_DIM, HIDDEN_DIM, l_seed+4, pair_fitnesses, POPULATION_SIZE);
            
            update_matrix(model->mlp_weights[l][0], HIDDEN_DIM * 4, HIDDEN_DIM, l_seed+5, pair_fitnesses, POPULATION_SIZE);
            update_matrix(model->mlp_weights[l][1], HIDDEN_DIM, HIDDEN_DIM * 4, l_seed+6, pair_fitnesses, POPULATION_SIZE);
        }
        update_matrix(model->head, VOCAB_SIZE, HIDDEN_DIM, step_seed+999, pair_fitnesses, POPULATION_SIZE);

        total_tokens += SEQ_LEN;
    }

    printf("Training Done.\n");
    free(ds.data); 
    aligned_free_portable(model);  // Liberar memoria alineada
    free(logits); 
    free(pair_fitnesses);
    aligned_free_portable(pop_states);  // Liberar memoria alineada
    return 0;
}
