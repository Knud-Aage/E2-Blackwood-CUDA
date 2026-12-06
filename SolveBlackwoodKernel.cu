/**
 * SolveBlackwoodKernel.cu
 *
 * A genuinely faithful GPU-native port of Joshua Blackwood's own algorithm
 * (github.com/jblackwood345/EternityII_Solver). That kernel stays untouched;
 * this is a new, separate, additive kernel, built so a real three-way comparison is
 * possible: CPU-only (dk.puzzle.blackwood.BlackwoodSolver), the existing
 * generic-index hybrid (solvePBP), and this.
 *
 * IMPORTANT: this kernel deliberately has NO runtime border/mismatch check.
 * Blackwood's own algorithm doesn't have one either. Border-colour
 * correctness comes from hard rotation filters already baked into table construction (see
 * BlackwoodSolver.prepare(): bottomSides/leftSides/topSides/rightSides (both variants)/start are
 * each locked to one rotation). Do not "fix" this back in -- it would be unfaithful, not just redundant.
 *
 * All colours are Blackwood's own raw 0-22 numbering throughout.
 *
 * Candidate packing (single int32, mirrors this project's existing
 * getNorth/getEast-style bit packing): byte0 = pieceNumber-1 (0-255),
 * byte1 = topSide (0-22), byte2 = rightSide (0-22), byte3 = rotation
 * (bits0-1) | breakCount (bits2-3, 0-2 -- widened 2026-09-12 from a single bit for
 * DOUBLE_BREAK_STEP, see below; addCandidateIfValid still filters out anything higher)
 * | heuristicSideCount (bits4-6, 0-4). Empty-cell sentinel is -1, matching
 * SolveEternityKernel.cu's own convention.
 * MUST stay in lockstep with BwGpuTables.pack/unpack (Java side) -- nothing enforces that
 * automatically; rebuild the .ptx (build-kernel.ps1) after changing either.
 *
 * Each thread's full search state (board, cursors, break/heuristic bookkeeping, piece-used bits,
 * bottomSides table, RNG, depth, best-ever board) is checkpointed to global memory every launch
 * and reloaded at the start of the next (d_needsInit, d_persist* buffers), so search continues
 * across launches within one epoch (BlackwoodGpuRunner.EPOCH_LAUNCHES) instead of restarting. A
 * thread that exhausts mid-launch reseeds immediately (newAttempt()) rather than idling.
 *
 * 2026-12-03, memory layout: the search itself is unchanged -- same random draws, same order of every
 * step, same node counts, same boards -- but a thread now touches far less memory per node (about
 * twice the nodes per second on the RTX 5070 Laptop, measured next to the running solver):
 *  - the running break and heuristic totals are two registers instead of two int[256] arrays; lifting a
 *    piece subtracts what that piece had added;
 *  - the 256 used-piece bits live in four 64-bit registers instead of an array;
 *  - next[step] is the candidate's absolute position in the payload, so a backtrack goes on from there
 *    without working out which list it was in;
 *  - every candidate list ends with an END record (break count 3, more than any step allows), so a
 *    scan needs no length. BwGpuTables writes those records, and c_tableFormat makes a kernel and a
 *    host that disagree about it refuse to run together;
 *  - what a step needs (cell, table, break ceiling, heuristic minimum) is one word in shared memory.
 * A cell the search has backtracked out of keeps its old record; copyBoard() writes -1 there whenever a
 * board leaves the search (best board, deep boards, checkpoint between launches).
 */
// one CSR table added per non-center Eternity II clue piece (208, 255,
// 181, 249 -- see BlackwoodSolver.HINT_PINS in the Java source for the full derivation). This
// #define sizes c_csrOffset/c_csrCount below and MUST stay equal to BwGpuTables.NUM_TABLES on the
// Java side -- nothing enforces that automatically. Rebuild the .ptx (build-kernel.ps1) after
// changing this.
#define NUM_TABLES 14
#define KEY_SPACE  529
#define TABLE_CORNERS         0
#define TABLE_LEFT_SIDES      1
#define TABLE_TOP_SIDES       2
#define TABLE_RIGHT_NOBREAK   3
#define TABLE_RIGHT_BREAK     4
#define TABLE_MIDDLES_NOBREAK 5
#define TABLE_MIDDLES_BREAK   6
#define TABLE_SOUTH_START     7
#define TABLE_WEST_START      8
#define TABLE_START           9
#define TABLE_HINT_208        10
#define TABLE_HINT_255        11
#define TABLE_HINT_181        12
#define TABLE_HINT_249        13

#define FIRST_BREAK_INDEX   201
#define HEURISTIC_MAX_INDEX 160
#define MAX_BOTTOM_PAYLOAD  96
// 2026-09-12: ported from Eternity2_CPU's double-breaks branch. Which step gets to spend 2 breaks
// at once instead of 1, when DOUBLE_BREAK_ENABLED. MUST equal BwUtil.DOUBLE_BREAK_STEP -- nothing
// enforces that automatically. Whether double-break candidates exist in the uploaded tables at all
// is controlled entirely by BwUtil.DOUBLE_BREAK_ENABLED at prepare()-time (host side, before
// upload) -- this kernel needs no separate runtime flag, since a breakCount==2 record simply never
// appears in c_csrOffset/c_csrCount/payload when the flag was off when the tables were built.
#define DOUBLE_BREAK_STEP 239

// Deep-board capture (2026-09-21). A thread keeps only its first board to beat its own record for a
// whole epoch, so almost every deep board the search visits was thrown away. With deepMinDepth > 0
// every forward step that reaches DEEP_STATS_MIN pieces or more is counted per depth, and every
// board at deepMinDepth or deeper is copied into d_deepBoards (first come, first served, up to
// deepCapacity per launch; d_deepCount keeps counting past that so the host sees the overflow and
// can raise the threshold). deepMinDepth == 0 turns all of it off. MUST equal the constants of the
// same names in BlackwoodGpuEngine -- nothing enforces that automatically.
#define DEEP_STATS_MIN   249
#define DEEP_STATS_SLOTS 8      // depths 249..256
#define DEEP_STRIDE      257    // 256 packed records, then the depth (pieces placed)

// recordDeep() indexes deepArrivals[min(depth, 256) - DEEP_STATS_MIN]. If these constants drift apart the
// atomicAdd lands past the 8-slot buffer in global memory instead of failing, so make the relationship a compile error.
static_assert(DEEP_STATS_MIN + DEEP_STATS_SLOTS == 257, "deepArrivals must have one slot per depth DEEP_STATS_MIN..256");
static_assert(DEEP_STRIDE == 257, "a deep-board record is 256 packed cells plus the depth");
static_assert(KEY_SPACE == 23 * 23, "candidate keys are left * 23 + bottom over colours 0..22");

// The END record behind every candidate list. MUST equal BwGpuTables.END_RECORD.
#define END_RECORD (3 << 26)
// Version of the candidate-table layout this kernel reads. MUST equal BwGpuTables.TABLE_FORMAT: the host uploads its own version into
// c_tableFormat (a kernel from before 2026-12-03 has no such symbol, so the upload fails), and the kernel does nothing when they differ.
#define TABLE_FORMAT 2
// A thread looks this often (in nodes) whether another one has solved the puzzle.
#define SOLVED_CHECK_NODES 4096ULL

__constant__ int c_tableFormat;
__constant__ int c_csrOffset[NUM_TABLES * KEY_SPACE];        // 29,624 B (14 * 529 * 4)
__constant__ int c_csrCount [NUM_TABLES * KEY_SPACE];        // 29,624 B (14 * 529 * 4)
__constant__ int c_bottomRawOffset[23];                      // 92 B
__constant__ int c_bottomRawCount [23];                      // 92 B
__constant__ int c_bottomRawPayload[MAX_BOTTOM_PAYLOAD];     // 384 B, real count ~56
__constant__ int c_stepToTableId[256];                       // 1,024 B; row-0 steps hold an unused sentinel
__constant__ int c_stepBoardIdx[256];                        // 1,024 B; row*16+col per step
__constant__ int c_breakArray[256];                          // 1,024 B
__constant__ int c_heuristicArray[256];                      // 1,024 B

__device__ inline int bwPieceNum(int r)       { return (r & 0xFF) + 1; }
__device__ inline int bwTopSide(int r)        { return (r >> 8)  & 0xFF; }
__device__ inline int bwRightSide(int r)      { return (r >> 16) & 0xFF; }
__device__ inline int bwRotation(int r)       { return (r >> 24) & 0x3; }
// Widened 2026-09-12 from 1 bit (0-1) to 2 bits (0-2) for DOUBLE_BREAK_STEP -- MUST stay in
// lockstep with BwGpuTables.pack/unpack (Java side; bwHeuristicCount below shifted to match).
__device__ inline int bwBreakCount(int r)     { return (r >> 26) & 0x3; }
__device__ inline int bwHeuristicCount(int r) { return (r >> 28) & 0x7; }

// xorshift64* -- lightweight in-kernel PRNG. No curand infrastructure exists
// anywhere in this codebase (dependency present in pom.xml/cp.txt, zero
// actual device-side usage); adding it for one kernel's candidate-order
// jitter isn't worth the new dependency surface. This mirrors the
// DISTRIBUTION SHAPE of BwUtil's java.util.Random-based jitter (uniform
// picks, same score formulas, same re-randomization cadence) -- NOT
// java.util.Random's exact algorithm or draw order. A GPU thread and a CPU
// attempt given "the same seed" will legitimately produce different boards;
// that's expected, not a bug.
__device__ inline unsigned long long xorshift64star(unsigned long long *state) {
    unsigned long long x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x * 0x2545F4914F6CDD1DULL;
}

// Uniform int in [0, bound) -- mirrors java.util.Random.nextInt(bound)'s
// CONTRACT (uniform over the range), not its rejection-sampling algorithm.
__device__ inline int randInt(unsigned long long *state, unsigned int bound) {
    if (bound == 0) return 0;
    return (int)(xorshift64star(state) % (unsigned long long)bound);
}

// What a step needs, in one word: bits 0-7 cell, 8-11 table, 12-15 break ceiling, 16-25 heuristic minimum, 26 bottom-row list, 27 double-break step
__device__ inline unsigned int packStep(int step) {
    int cell = c_stepBoardIdx[step];
    int table = c_stepToTableId[step];
    bool bottom = cell < 15;                       // row 0 except the last corner
    if (cell == 15) table = TABLE_CORNERS;
    int need = step <= HEURISTIC_MAX_INDEX ? c_heuristicArray[step] : 0;
    return (unsigned)cell | (unsigned)(table & 15) << 8 | (unsigned)c_breakArray[step] << 12 | (unsigned)need << 16
         | (bottom ? 1u << 26 : 0u) | (step == DOUBLE_BREAK_STEP ? 1u << 27 : 0u);
}

// The 256 used-piece bits (piece number - 1). Keep every Used that the search loop touches out of noinline calls: passing its address would push it back into memory.
struct Used {
    unsigned long long a, b, c, d;
    __device__ __forceinline__ void clearAll() { a = b = c = d = 0; }
    __device__ __forceinline__ unsigned long long word(int i) const {
        return (i & 128) ? ((i & 64) ? d : c) : ((i & 64) ? b : a);
    }
    __device__ __forceinline__ bool get(int i) const { return (word(i) >> (i & 63)) & 1ULL; }
    __device__ __forceinline__ void flip(int i) {
        unsigned long long m = 1ULL << (i & 63);
        int w = i >> 6;
        a ^= w == 0 ? m : 0ULL;  b ^= w == 1 ? m : 0ULL;  c ^= w == 2 ? m : 0ULL;  d ^= w == 3 ? m : 0ULL;
    }
    __device__ void load(const unsigned int* p) {
        a = p[0] | (unsigned long long)p[1] << 32; b = p[2] | (unsigned long long)p[3] << 32;
        c = p[4] | (unsigned long long)p[5] << 32; d = p[6] | (unsigned long long)p[7] << 32;
    }
    __device__ void store(unsigned int* p) const {
        p[0] = (unsigned)a; p[1] = (unsigned)(a >> 32); p[2] = (unsigned)b; p[3] = (unsigned)(b >> 32);
        p[4] = (unsigned)c; p[5] = (unsigned)(c >> 32); p[6] = (unsigned)d; p[7] = (unsigned)(d >> 32);
    }
};

// Copies the first `filled` steps of the board; every other cell becomes -1. The search leaves old records in cells it has backtracked out of.
__device__ __noinline__ void copyBoard(int* dst, const int* board, int filled, const unsigned int* steps) {
    for (int i = 0; i < 256; i++) dst[i] = -1;
    for (int s = 0; s < filled; s++) { int c = steps[s] & 255; dst[c] = board[c]; }
}

__device__ __noinline__ void recordDeep(int depth, const int* board, const unsigned int* steps, int minDepth, int capacity,
                                        int* deepBoards, int* deepCount, unsigned long long* deepArrivals)
{
    atomicAdd(&deepArrivals[(depth > 256 ? 256 : depth) - DEEP_STATS_MIN], 1ULL);
    if (depth >= minDepth) {
        int slot = atomicAdd(deepCount, 1);
        if (slot < capacity) {
            int* dst = deepBoards + (size_t)slot * DEEP_STRIDE;
            copyBoard(dst, board, depth, steps);
            dst[256] = depth;
        }
    }
}

// This attempt's own random order of the bottom-row pieces: same random draws and same order as the original, plus the end record per bucket.
__device__ void buildBottom(int* bsStart, int* bs, unsigned long long* rngState)
{
    int keys[MAX_BOTTOM_PAYLOAD];
    int fillPos = 0;
    for (int left = 0; left < 23; left++) {
        int rawOff = c_bottomRawOffset[left], rawCnt = c_bottomRawCount[left];
        bsStart[left] = fillPos;
        for (int i = 0; i < rawCnt; i++) {
            int rec = c_bottomRawPayload[rawOff + i];
            keys[i] = (bwHeuristicCount(rec) > 0 ? 100 : 0) + randInt(rngState, 99);
            bs[fillPos + i] = rec;
        }
        for (int i = 1; i < rawCnt; i++) {
            int keyVal = keys[i], recVal = bs[fillPos + i], j = i - 1;
            while (j >= 0 && keys[j] < keyVal) { keys[j + 1] = keys[j]; bs[fillPos + j + 1] = bs[fillPos + j]; j--; }
            keys[j + 1] = keyVal; bs[fillPos + j + 1] = recVal;
        }
        bs[fillPos + rawCnt] = END_RECORD;
        fillPos += rawCnt + 1;
    }
}

// First candidate of the list a step searches when it is entered: depends on the top colour below and the right colour to the left.
__device__ __forceinline__ unsigned int firstCandidate(unsigned int st, const int* board, const int* bsStart) {
    int cell = st & 255;
    int west  = (cell & 15) ? bwRightSide(board[cell - 1]) : 0;
    if (st & (1u << 26)) return bsStart[west];
    int south = cell >= 16 ? bwTopSide(board[cell - 16]) : 0;
    return c_csrOffset[((st >> 8) & 15) * KEY_SPACE + west * 23 + south];
}

// Starts a new attempt and returns the number of pieces placed: from a saved board pulled back a random number of steps when seeding is on (except for
// freshFractionPercent of the attempts), otherwise from a random corner. A seeded piece is LOOKED UP in its step's candidate list and next[step] set behind
// it, so a later backtrack goes on with the alternatives nobody has tried. A seed that cannot be replayed to its target just starts shallower.
__device__ __noinline__ int newAttempt(
    const int* payload, const int* d_seedBoards, const int* d_seedDepths, int numSeeds, int maxRetreat, int freshFractionPercent,
    unsigned int* d_seedShortfalls, int* board, unsigned int* next, Used* used, int* bsStart, int* bs, const unsigned int* steps, unsigned long long* rng)
{
    bool goFresh = (freshFractionPercent > 0) && (randInt(rng, 100) < (unsigned int)freshFractionPercent);
    if (numSeeds > 0 && !goFresh) {
        int seedIdx = randInt(rng, (unsigned int)numSeeds);
        const int* seed = d_seedBoards + (size_t)seedIdx * 256;
        int target = d_seedDepths[seedIdx] - 1 - ((maxRetreat > 0) ? randInt(rng, (unsigned int)(maxRetreat + 1)) : 0);
        if (target < 0) target = 0;
        used->clearAll();
        buildBottom(bsStart, bs, rng);
        int step = 0;
        for (; step <= target; step++) {
            int want = seed[step];
            if (want < 0) break;
            int piece = want >> 2, rot = want & 3;
            if (piece < 1 || piece > 256 || used->get(piece - 1)) break;
            unsigned int st = steps[step];
            bool bottom = step > 0 && (st & (1u << 26));
            unsigned int at = step == 0 ? c_csrOffset[TABLE_CORNERS * KEY_SPACE] : firstCandidate(st, board, bsStart);
            int rec;
            while (true) {
                rec = bottom ? bs[at] : payload[at];
                at++;
                if (bwBreakCount(rec) == 3 || (bwPieceNum(rec) == piece && bwRotation(rec) == rot)) break;
            }
            if (bwBreakCount(rec) == 3) break;
            board[st & 255] = rec;
            used->flip(piece - 1);
            next[step] = at;
        }
        if (step < target + 1) atomicAdd(d_seedShortfalls, 1u);
        if (step >= 1) return step;
    }
    used->clearAll();
    buildBottom(bsStart, bs, rng);
    int off = c_csrOffset[TABLE_CORNERS * KEY_SPACE], cnt = c_csrCount[TABLE_CORNERS * KEY_SPACE];
    board[0] = payload[off + randInt(rng, (unsigned int)cnt)];
    used->flip(bwPieceNum(board[0]) - 1);
    return 1;
}

// Break and heuristic totals of the first `filled` steps (the first corner piece never counts as a break).
__device__ __forceinline__ void cumulate(const int* board, int filled, const unsigned int* steps, int* breaks, int* heur) {
    int b = 0, h = 0;
    for (int s = 0; s < filled; s++) { int r = board[steps[s] & 255]; if (s > 0) b += bwBreakCount(r); h += bwHeuristicCount(r); }
    *breaks = b; *heur = h;
}

// One thread's share of a launch: loads its search state, runs up to stepBudget nodes, stores the state again.
__device__ __forceinline__ void runPacked(int tid,
    const int* d_payload,
    int numTableVariants,
    int payloadStride,
    unsigned long long seedBase,
    unsigned long long stepBudget,
    int  numThreads,
    int* d_gpuHighScore,
    int* d_bestBoardOut,
    int* d_solution,
    int* d_solvedFlag,
    unsigned long long* d_totalNodes,
    int* d_threadDepths,
    int* d_persistBoard,
    int* d_persistPieceIndexToTryNext,
    int* d_persistCumulativeBreaks,
    int* d_persistCumulativeHeuristicSideCount,
    unsigned int* d_persistPieceUsedBits,
    int* d_persistBsOffset,
    int* d_persistBsCount,
    int* d_persistBsPayload,
    int* d_persistTableVariant,
    unsigned long long* d_persistRngState,
    int* d_persistSolveIndex,
    int* d_persistBestBoard,
    int* d_persistBestPiecesPlaced,
    int* d_needsInit,
    const int* d_seedBoards,
    const int* d_seedDepths,
    int numSeeds,
    int maxRetreat,
    int freshFractionPercent,
    unsigned int* d_seedShortfalls,
    int* d_deepBoards,
    int* d_deepCount,
    int deepMinDepth,
    int deepCapacity,
    unsigned long long* d_deepArrivals,
    unsigned long long* d_persistAttemptNodeCount, unsigned long long attemptNodeCap
    , const unsigned int* steps)         // packStep() of every step, in shared memory
{
    int board[256];        // candidate record per cell, only valid for the steps the search has filled
    unsigned int next[256]; // per step: the candidate to try next (index into the payload), 0 = this step has just been entered
    int bsStart[23];
    int bs[MAX_BOTTOM_PAYLOAD];
    Used used;
    unsigned long long rng, attemptNodes;
    int s, best, breaks, heur, tableVariant;
    bool fresh;            // step s has just been entered; otherwise its piece has to be lifted and the scan goes on behind it
    const int* payload;

    const int P256 = tid * 256, P23 = tid * 23, P96 = tid * MAX_BOTTOM_PAYLOAD, P8 = tid * 8;

    if (d_needsInit[tid]) {
        rng = seedBase ^ ((unsigned long long)tid * 0x9E3779B97F4A7C15ULL);
        if (rng == 0) rng = 0x9E3779B97F4A7C15ULL;
        tableVariant = randInt(&rng, (unsigned int)numTableVariants);
        payload = d_payload + (size_t)tableVariant * (size_t)payloadStride;
        Used fromInit;
        s = newAttempt(payload, d_seedBoards, d_seedDepths, numSeeds, maxRetreat, freshFractionPercent, d_seedShortfalls,
                       board, next, &fromInit, bsStart, bs, steps, &rng);
        used = fromInit;
        fresh = true;
        best = s;
        copyBoard(d_persistBestBoard + P256, board, s, steps);
        attemptNodes = 0;
        d_needsInit[tid] = 0;
    } else {
        for (int i = 0; i < 256; i++) { board[i] = d_persistBoard[P256 + i]; next[i] = d_persistPieceIndexToTryNext[P256 + i]; }
        used.load(d_persistPieceUsedBits + P8);
        for (int i = 0; i < 23; i++) bsStart[i] = d_persistBsOffset[P23 + i];
        for (int i = 0; i < MAX_BOTTOM_PAYLOAD; i++) bs[i] = d_persistBsPayload[P96 + i];
        tableVariant = d_persistTableVariant[tid];
        payload = d_payload + (size_t)tableVariant * (size_t)payloadStride;
        rng = d_persistRngState[tid];
        s = d_persistSolveIndex[tid];
        best = d_persistBestPiecesPlaced[tid];
        attemptNodes = d_persistAttemptNodeCount[tid];
        fresh = s < 1 || next[s] == 0;
    }
    cumulate(board, fresh ? s : s + 1, steps, &breaks, &heur);

    unsigned long long nodeCount = 0, attemptStart = 0;   // nodeCount when this attempt started or was resumed
    unsigned long long stop = 1;                          // the next nodeCount at which the rare checks are due
    bool completed = false;

    while (true) {
        nodeCount++;

        if (s > best) {
            best = s;
            copyBoard(d_persistBestBoard + P256, board, s, steps);
            if (s >= 256) { completed = true; break; }
        }

        if (nodeCount >= stop || s < 1) {
            if (nodeCount > stepBudget) break;
            if (*(volatile int*)d_solvedFlag == 1) break;
            unsigned long long an = attemptNodes + (nodeCount - attemptStart);
            if (s < 1 || (attemptNodeCap > 0 && an > attemptNodeCap)) {
                tableVariant = randInt(&rng, (unsigned int)numTableVariants);
                payload = d_payload + (size_t)tableVariant * (size_t)payloadStride;
                Used fromRestart;
                s = newAttempt(payload, d_seedBoards, d_seedDepths, numSeeds, maxRetreat, freshFractionPercent, d_seedShortfalls,
                               board, next, &fromRestart, bsStart, bs, steps, &rng);
                used = fromRestart;
                fresh = true;
                cumulate(board, s, steps, &breaks, &heur);
                attemptNodes = 0; attemptStart = nodeCount; stop = nodeCount + 1;
                continue;
            }
            stop = nodeCount + SOLVED_CHECK_NODES;
            if (stop > stepBudget + 1) stop = stepBudget + 1;
            if (attemptNodeCap > 0 && stop > nodeCount + (attemptNodeCap + 1 - an)) stop = nodeCount + (attemptNodeCap + 1 - an);
        }

        unsigned int st = steps[s];
        int cell = st & 255;
        unsigned int at;
        if (fresh) {
            at = firstCandidate(st, board, bsStart);
        } else {
            at = next[s];
            int old = board[cell];
            used.flip(old & 255);
            breaks -= bwBreakCount(old);
            heur -= bwHeuristicCount(old);
        }

        int cap = (int)((st >> 12) & 15) - breaks;
        int most = (st & (1u << 27)) ? 2 : 1;
        if (cap > most) cap = most;
        int need = (int)((st >> 16) & 1023) - heur;
        bool bottom = st & (1u << 26);

        int rec;
        bool found = false;
        while (true) {
            rec = bottom ? bs[at] : payload[at];
            at++;
            if (bwBreakCount(rec) > cap) break;
            if (used.get(rec & 255)) continue;
            found = bwHeuristicCount(rec) >= need;
            break;
        }

        if (found) {
            board[cell] = rec;
            next[s] = at;
            used.flip(rec & 255);
            breaks += bwBreakCount(rec);
            heur += bwHeuristicCount(rec);
            s++;
            if (deepMinDepth > 0 && s >= DEEP_STATS_MIN)
                recordDeep(s, board, steps, deepMinDepth, deepCapacity, d_deepBoards, d_deepCount, d_deepArrivals);
        } else {
            s--;
        }
        fresh = found;
    }

    if (completed) {
        if (atomicExch(d_solvedFlag, 1) == 0) copyBoard(d_solution, board, 256, steps);
        d_needsInit[tid] = 1;
    } else {
        copyBoard(d_persistBoard + P256, board, fresh ? s : s + 1, steps);
        if (fresh && s >= 0) next[s] = 0;
        for (int i = 0; i < 256; i++) d_persistPieceIndexToTryNext[P256 + i] = next[i];
        used.store(d_persistPieceUsedBits + P8);
        for (int i = 0; i < 23; i++) d_persistBsOffset[P23 + i] = bsStart[i];
        for (int i = 0; i < MAX_BOTTOM_PAYLOAD; i++) d_persistBsPayload[P96 + i] = bs[i];
        d_persistTableVariant[tid] = tableVariant;
        d_persistRngState[tid] = rng;
        d_persistSolveIndex[tid] = s;
        d_persistBestPiecesPlaced[tid] = best;
        d_persistAttemptNodeCount[tid] = attemptNodes + (nodeCount - attemptStart);
    }

    int globalMax = *d_gpuHighScore & 0x0FFFFFFF;
    while (best > globalMax) {
        int oldVal = atomicCAS(d_gpuHighScore, globalMax, best | 0x40000000);
        if (oldVal == globalMax) {
            for (int i = 0; i < 256; i++) d_bestBoardOut[i] = d_persistBestBoard[P256 + i];
            __threadfence();
            atomicExch(d_gpuHighScore, best);
            break;
        }
        globalMax = oldVal & 0x0FFFFFFF;
    }
    atomicAdd(d_totalNodes, nodeCount);
    d_threadDepths[tid] = best;
}

extern "C" __global__ void solveBlackwoodDfs(
    const int* d_payload,
    int numTableVariants,
    int payloadStride,
    unsigned long long seedBase,
    unsigned long long stepBudget,
    int  numThreads,
    int* d_gpuHighScore,
    int* d_bestBoardOut,
    int* d_solution,
    int* d_solvedFlag,
    unsigned long long* d_totalNodes,
    int* d_threadDepths,
    int* d_persistBoard,
    int* d_persistPieceIndexToTryNext,
    int* d_persistCumulativeBreaks,
    int* d_persistCumulativeHeuristicSideCount,
    unsigned int* d_persistPieceUsedBits,
    int* d_persistBsOffset,
    int* d_persistBsCount,
    int* d_persistBsPayload,
    int* d_persistTableVariant,
    unsigned long long* d_persistRngState,
    int* d_persistSolveIndex,
    int* d_persistBestBoard,
    int* d_persistBestPiecesPlaced,
    int* d_needsInit,
    const int* d_seedBoards,
    const int* d_seedDepths,
    int numSeeds,
    int maxRetreat,
    int freshFractionPercent,
    unsigned int* d_seedShortfalls,
    int* d_deepBoards,
    int* d_deepCount,
    int deepMinDepth,
    int deepCapacity,
    unsigned long long* d_deepArrivals,
    unsigned long long* d_persistAttemptNodeCount, unsigned long long attemptNodeCap
)
{
    __shared__ unsigned int sm_steps[256];     // one word per step, filled by the block itself (blockDim.x is 256: one entry per thread)
    sm_steps[threadIdx.x] = packStep(threadIdx.x);
    __syncthreads();
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= numThreads || c_tableFormat != TABLE_FORMAT) return;   // after the sync: every thread of the block must reach it
    runPacked(tid, d_payload, numTableVariants, payloadStride, seedBase, stepBudget, numThreads, d_gpuHighScore, d_bestBoardOut, d_solution, d_solvedFlag, d_totalNodes, d_threadDepths, d_persistBoard, d_persistPieceIndexToTryNext, d_persistCumulativeBreaks, d_persistCumulativeHeuristicSideCount, d_persistPieceUsedBits, d_persistBsOffset, d_persistBsCount, d_persistBsPayload, d_persistTableVariant, d_persistRngState, d_persistSolveIndex, d_persistBestBoard, d_persistBestPiecesPlaced, d_needsInit, d_seedBoards, d_seedDepths, numSeeds, maxRetreat, freshFractionPercent, d_seedShortfalls, d_deepBoards, d_deepCount, deepMinDepth, deepCapacity, d_deepArrivals, d_persistAttemptNodeCount, attemptNodeCap, sm_steps);
}

extern "C" __global__ void solveBlackwoodDfsShared(
    const int* d_payload,
    int numTableVariants,
    int payloadStride,
    unsigned long long seedBase,
    unsigned long long stepBudget,
    int  numThreads,
    int* d_gpuHighScore,
    int* d_bestBoardOut,
    int* d_solution,
    int* d_solvedFlag,
    unsigned long long* d_totalNodes,
    int* d_threadDepths,
    int* d_persistBoard,
    int* d_persistPieceIndexToTryNext,
    int* d_persistCumulativeBreaks,
    int* d_persistCumulativeHeuristicSideCount,
    unsigned int* d_persistPieceUsedBits,
    int* d_persistBsOffset,
    int* d_persistBsCount,
    int* d_persistBsPayload,
    int* d_persistTableVariant,
    unsigned long long* d_persistRngState,
    int* d_persistSolveIndex,
    int* d_persistBestBoard,
    int* d_persistBestPiecesPlaced,
    int* d_needsInit,
    const int* d_seedBoards,
    const int* d_seedDepths,
    int numSeeds,
    int maxRetreat,
    int freshFractionPercent,
    unsigned int* d_seedShortfalls,
    int* d_deepBoards,
    int* d_deepCount,
    int deepMinDepth,
    int deepCapacity,
    unsigned long long* d_deepArrivals,
    unsigned long long* d_persistAttemptNodeCount, unsigned long long attemptNodeCap
)
{
    __shared__ unsigned int sm_steps[256];     // one word per step, filled by the block itself (blockDim.x is 256: one entry per thread)
    sm_steps[threadIdx.x] = packStep(threadIdx.x);
    __syncthreads();
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= numThreads || c_tableFormat != TABLE_FORMAT) return;   // after the sync: every thread of the block must reach it
    runPacked(tid, d_payload, numTableVariants, payloadStride, seedBase, stepBudget, numThreads, d_gpuHighScore, d_bestBoardOut, d_solution, d_solvedFlag, d_totalNodes, d_threadDepths, d_persistBoard, d_persistPieceIndexToTryNext, d_persistCumulativeBreaks, d_persistCumulativeHeuristicSideCount, d_persistPieceUsedBits, d_persistBsOffset, d_persistBsCount, d_persistBsPayload, d_persistTableVariant, d_persistRngState, d_persistSolveIndex, d_persistBestBoard, d_persistBestPiecesPlaced, d_needsInit, d_seedBoards, d_seedDepths, numSeeds, maxRetreat, freshFractionPercent, d_seedShortfalls, d_deepBoards, d_deepCount, deepMinDepth, deepCapacity, d_deepArrivals, d_persistAttemptNodeCount, attemptNodeCap, sm_steps);
}

