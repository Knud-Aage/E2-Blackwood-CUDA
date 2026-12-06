package dk.puzzle.gpu;

import dk.puzzle.blackwood.BwGpuTables;
import jcuda.Pointer;
import jcuda.Sizeof;
import jcuda.driver.*;

import java.util.Arrays;

import static jcuda.driver.JCudaDriver.*;

public class BlackwoodGpuEngine {

    private static final int MAX_THREADS = 20_000;
    // Headroom over the real, measured sizes. Baseline (DOUBLE_BREAK_ENABLED=false): payload
    // ~38,675, bottomRawPayload exactly 56. 2026-09-12: bumped from 50,000 after porting
    // DOUBLE_BREAK_ENABLED from Eternity2_CPU -- breakCount==2 candidates require BOTH sides to
    // mismatch (22x22=484 raw (left,bottom) combinations per rotation) vs. breakCount<=1's single
    // exact-match point or one-sided 22-wide cross, so allowing it roughly 10x's the payload of
    // every allowBreaks=true table (topSides, rightSidesWithBreaks, middlesWithBreak, the 4 hint
    // tables): measured 418,311 with the flag on. Caught by an actual smoke-test run, not by
    // compilation or the existing unit tests, which only exercise the flag-off default. Keep these
    // constants in sync with BwGpuTablesTest's own thresholds if either ever needs to move.
    private static final int MAX_PAYLOAD_SIZE = 500_000;
    private static final int MAX_BOTTOM_PAYLOAD_SIZE = 96;
    // Independently-jittered copies of the main payload a thread can be assigned to for the
    // lifetime of one attempt, so 16384 threads stop sharing one frozen candidate ordering for an
    // entire epoch. d_payload is sized MAX_PAYLOAD_SIZE * MAX_TABLE_VARIANTS; at 500,000 ints each,
    // 64 variants is 128 MB of global memory -- still trivial next to an 8 GB card. Headroom over
    // any realistic numVariants, same convention as MAX_THREADS.
    private static final int MAX_TABLE_VARIANTS = 64;

    private static final String PRODUCTION_PTX = "SolveBlackwoodKernel.ptx";
    private static final String PROFILE_PTX = "SolveBlackwoodKernel.profile.ptx";
    /** Must match BW_PC_SLOTS in SolveBlackwoodKernel.cu. */
    public static final int PROFILE_COUNTER_SLOTS = 16;

    /** Must match DEEP_STATS_MIN / DEEP_STATS_SLOTS / DEEP_STRIDE in SolveBlackwoodKernel.cu. */
    public static final int DEEP_STATS_MIN = 249;
    public static final int DEEP_STATS_SLOTS = 8;
    public static final int DEEP_STRIDE = 257;
    /** Most boards one launch can hand back; the kernel keeps counting arrivals past its capacity. */
    public static final int MAX_DEEP_CAPACITY = 16_384;

    private CUfunction blackwoodDfsFunction;
    private CUfunction blackwoodDfsSharedFunction;
    private CUmodule cuModule;

    /**
     * When true this engine loaded {@link #PROFILE_PTX} (built by
     * build-blackwood-profile-ptx.ps1 with -DBW_PROFILE_COUNTERS), whose kernel takes one extra
     * trailing parameter for the warp-divergence counters. The production PTX has no such
     * parameter, so this flag decides the argument list -- passing the wrong one is an immediate
     * launch failure, not a silent misread.
     */
    private final boolean profilingEnabled;

    // Persistent device buffers -- allocated once, reused every launch.
    private CUdeviceptr d_payload;
    private CUdeviceptr d_gpuHighScore;
    private CUdeviceptr d_bestBoardOut;
    private CUdeviceptr d_solution;
    private CUdeviceptr d_solvedFlag;
    private CUdeviceptr d_totalNodes;
    private CUdeviceptr d_threadDepths;

    private CUdeviceptr d_persistBoard;
    private CUdeviceptr d_persistPieceIndexToTryNext;
    private CUdeviceptr d_persistCumulativeBreaks;
    private CUdeviceptr d_persistCumulativeHeuristicSideCount;
    private CUdeviceptr d_persistPieceUsedBits;
    private CUdeviceptr d_persistBsOffset;
    private CUdeviceptr d_persistBsCount;
    private CUdeviceptr d_persistBsPayload;
    private CUdeviceptr d_persistRngState;
    private CUdeviceptr d_persistSolveIndex;
    private CUdeviceptr d_persistBestBoard;
    private CUdeviceptr d_persistBestPiecesPlaced;
    private CUdeviceptr d_needsInit;
    // Per-thread node count for the thread's CURRENT attempt (across however many launches it has
    // run), independent of d_totalNodes' launch-wide sum. 0 unless attemptNodeCap is set -- see
    // configureAttemptNodeCap.
    private CUdeviceptr d_persistAttemptNodeCount;
    private volatile long attemptNodeCap = 0L;
    private CUdeviceptr d_profileCounters; // null unless profilingEnabled
    // Which of the numTableVariants independently-jittered payload copies this thread is using for
    // the lifetime of its current attempt -- chosen once (alongside bsPayload) when a new attempt
    // starts, persisted unchanged across launches like every other per-attempt field. Defaults to
    // numTableVariants=1 (every thread reads variant 0; payloadStride is MAX_PAYLOAD_SIZE, set by
    // uploadTables), which is exactly today's shared-table behaviour, so this is off unless
    // deliberately turned up.
    private CUdeviceptr d_persistTableVariant;

    // Deep-board capture (see recordDeepArrival in SolveBlackwoodKernel.cu). Off until
    // configureDeepCapture is called with a minimum depth.
    private CUdeviceptr d_deepBoards;
    private CUdeviceptr d_deepCount;
    private CUdeviceptr d_deepArrivals;
    private volatile int deepMinDepth = 0;
    private volatile int deepCapacity = 4096;
    private volatile DeepCapture lastDeepCapture;

    private volatile int numTableVariants = 1;
    private volatile int payloadStride = 0;

    private volatile boolean sharedCacheEnabled = false;

    public BlackwoodGpuEngine() {
        this(false);
    }

    /**
     * @param profilingEnabled load the instrumented kernel instead of the production one. Only
     *                         {@code BlackwoodGpuProfileHarness} should pass true -- the counters
     *                         add atomic traffic, so a profiling run's throughput is not
     *                         representative of production throughput.
     */
    public BlackwoodGpuEngine(boolean profilingEnabled) {
        this.profilingEnabled = profilingEnabled;
        initCUDA();
    }

    private void initCUDA() {
        JCudaDriver.setExceptionsEnabled(true);
        cuInit(0);
        CUdevice device = new CUdevice();
        cuDeviceGet(device, 0);
        CUcontext cuContext = new CUcontext();
        // The blocking-sync flag has to go on THIS driver-API context. The runtime-API
        // cudaSetDeviceFlags call this replaced only configures the device's primary context,
        // which this engine never uses, so cuCtxSynchronize() was spin-waiting a CPU core for the
        // whole 5-8 s launch.
        cuCtxCreate(cuContext, CUctx_flags.CU_CTX_SCHED_BLOCKING_SYNC, device);

        cuModule = new CUmodule();
        cuModuleLoad(cuModule, profilingEnabled ? PROFILE_PTX : PRODUCTION_PTX);

        blackwoodDfsFunction = new CUfunction();
        cuModuleGetFunction(blackwoodDfsFunction, cuModule, "solveBlackwoodDfs");

        blackwoodDfsSharedFunction = new CUfunction();
        cuModuleGetFunction(blackwoodDfsSharedFunction, cuModule, "solveBlackwoodDfsShared");

        allocatePersistentBuffers();
        resetEpoch(); // every thread starts needing a fresh attempt on the very first launch
    }

    private void allocatePersistentBuffers() {
        d_payload      = alloc((long) MAX_PAYLOAD_SIZE * MAX_TABLE_VARIANTS * Sizeof.INT);
        d_gpuHighScore = alloc(Sizeof.INT);
        d_bestBoardOut = alloc(256L * Sizeof.INT);
        d_solution     = alloc(256L * Sizeof.INT);
        d_solvedFlag   = alloc(Sizeof.INT);
        d_totalNodes   = alloc(Sizeof.LONG);
        d_threadDepths = alloc((long) MAX_THREADS * Sizeof.INT);

        // Per-thread persistent search state, sized at MAX_THREADS regardless of the actual
        // numThreads a given run uses -- the kernel's own tid >= numThreads guard means any
        // unused tail entries are simply never touched, same convention as d_threadDepths above.
        d_persistBoard                         = alloc((long) MAX_THREADS * 256 * Sizeof.INT);
        d_persistPieceIndexToTryNext            = alloc((long) MAX_THREADS * 256 * Sizeof.INT);
        d_persistCumulativeBreaks               = alloc((long) MAX_THREADS * 256 * Sizeof.INT);
        d_persistCumulativeHeuristicSideCount   = alloc((long) MAX_THREADS * 256 * Sizeof.INT);
        d_persistPieceUsedBits                  = alloc((long) MAX_THREADS * 8 * Sizeof.INT);
        d_persistBsOffset                       = alloc((long) MAX_THREADS * 23 * Sizeof.INT);
        d_persistBsCount                        = alloc((long) MAX_THREADS * 23 * Sizeof.INT);
        d_persistBsPayload                      = alloc((long) MAX_THREADS * MAX_BOTTOM_PAYLOAD_SIZE * Sizeof.INT);
        d_persistRngState                       = alloc((long) MAX_THREADS * Sizeof.LONG);
        d_persistSolveIndex                     = alloc((long) MAX_THREADS * Sizeof.INT);
        d_persistBestBoard                      = alloc((long) MAX_THREADS * 256 * Sizeof.INT);
        d_persistBestPiecesPlaced               = alloc((long) MAX_THREADS * Sizeof.INT);
        d_needsInit                             = alloc((long) MAX_THREADS * Sizeof.INT);
        d_persistTableVariant                   = alloc((long) MAX_THREADS * Sizeof.INT);
        d_persistAttemptNodeCount               = alloc((long) MAX_THREADS * Sizeof.LONG);

        d_deepBoards   = alloc((long) MAX_DEEP_CAPACITY * DEEP_STRIDE * Sizeof.INT);
        d_deepCount    = alloc(Sizeof.INT);
        d_deepArrivals = alloc((long) DEEP_STATS_SLOTS * Sizeof.LONG);

        if (profilingEnabled) {
            d_profileCounters = alloc((long) PROFILE_COUNTER_SLOTS * Sizeof.LONG);
            resetProfileCounters();
        }
    }

    /**
     * When true, {@link #runBlackwoodDfs} launches {@code solveBlackwoodDfsShared} instead of
     * {@code solveBlackwoodDfs} -- identical search logic, but the four hot per-step tables
     * (stepToTableId/stepBoardIdx/breakArray/heuristicArray, read on every outer-loop iteration)
     * are cached in block-local {@code __shared__} memory instead of {@code __constant__} memory.
     * Default false preserves existing behaviour until deliberately flipped.
     */
    public boolean isSharedCacheEnabled() {
        return sharedCacheEnabled;
    }

    public void setSharedCacheEnabled(boolean enabled) {
        this.sharedCacheEnabled = enabled;
    }

    /**
     * Forces a thread to abandon its current attempt and start a fresh one (same random-corner,
     * random-table-variant draw as genuine exhaustion) once that attempt has spent more than
     * {@code cap} nodes, however many launches it has taken. 0 means off -- an attempt only ever
     * ends on genuine exhaustion or a solved board, today's behaviour.
     */
    public void configureAttemptNodeCap(long cap) {
        if (cap < 0) throw new IllegalArgumentException("cap must be >= 0 (0 = off), was " + cap);
        this.attemptNodeCap = cap;
    }

    /**
     * Reads back every thread's own best-ever board this epoch ({@code d_persistBestBoard}), as
     * {@code numThreads} consecutive 256-entry blocks of packed candidate records.
     *
     * <p>{@link #runBlackwoodDfs} only ever surfaces the single globally deepest board, which is
     * not enough to judge a population. Reading the whole population is what
     * makes it possible to ask how many DISTINCT boards a configuration actually produced and how
     * good they are -- the questions that decide whether exploration is paying for itself.</p>
     */
    public int[] readThreadBestBoards(int numThreads) {
        if (numThreads > MAX_THREADS) {
            throw new IllegalArgumentException("numThreads " + numThreads + " exceeds MAX_THREADS=" + MAX_THREADS);
        }
        int[] out = new int[numThreads * 256];
        cuMemcpyDtoH(Pointer.to(out), d_persistBestBoard, (long) numThreads * 256 * Sizeof.INT);
        return out;
    }

    /** Zeroes the divergence counters. Call before a measured batch of launches. */
    public void resetProfileCounters() {
        if (!profilingEnabled) throw new IllegalStateException("engine was not built with profiling enabled");
        cuMemcpyHtoD(d_profileCounters, Pointer.to(new long[PROFILE_COUNTER_SLOTS]),
                (long) PROFILE_COUNTER_SLOTS * Sizeof.LONG);
    }

    /** Reads the raw counter slots; indices match the BW_PC_* defines in SolveBlackwoodKernel.cu. */
    public long[] readProfileCounters() {
        if (!profilingEnabled) throw new IllegalStateException("engine was not built with profiling enabled");
        long[] out = new long[PROFILE_COUNTER_SLOTS];
        cuMemcpyDtoH(Pointer.to(out), d_profileCounters, (long) PROFILE_COUNTER_SLOTS * Sizeof.LONG);
        return out;
    }

    /**
     * Forces every thread to start a fresh attempt on its next launch, discarding any persisted
     * in-progress state. Must be called whenever {@link #uploadTables} replaces the candidate
     * tables -- a persisted resume cursor into a now-stale table would otherwise resume into the
     * wrong candidates. Also called once from the constructor for the very first launch.
     */
    public void resetEpoch() {
        int[] ones = new int[MAX_THREADS];
        Arrays.fill(ones, 1);
        cuMemcpyHtoD(d_needsInit, Pointer.to(ones), (long) MAX_THREADS * Sizeof.INT);
    }

    private static CUdeviceptr alloc(long bytes) {
        CUdeviceptr p = new CUdeviceptr();
        cuMemAlloc(p, bytes);
        return p;
    }

    private void uploadConstant(String symbol, int[] data, long bytes) {
        if ((long) data.length * Sizeof.INT != bytes) {
            // A short array would make the copy read past the end of the Java array (JNI does not check).
            throw new IllegalStateException("host table for " + symbol + " has " + data.length + " ints, expected "
                    + bytes / Sizeof.INT);
        }
        CUdeviceptr ptr = new CUdeviceptr();
        long[] size = new long[1];
        cuModuleGetGlobal(ptr, size, cuModule, symbol);
        if (size[0] != bytes) {
            throw new IllegalStateException("kernel constant " + symbol + " is " + size[0] + " bytes in "
                    + (profilingEnabled ? PROFILE_PTX : PRODUCTION_PTX) + " but the host is about to upload " + bytes
                    + " -- host and kernel are out of step (NUM_TABLES / KEY_SPACE / MAX_BOTTOM_PAYLOAD), rebuild the PTX");
        }
        cuMemcpyHtoD(ptr, Pointer.to(data), bytes);
    }

    /**
     * Single-variant convenience wrapper -- identical to uploading a {@code MultiVariantTableSet}
     * of one, i.e. today's original shared-table behaviour (every thread reads the same ordering).
     */
    public void uploadTables(BwGpuTables.GpuTableSet tables) {
        uploadTables(new BwGpuTables.MultiVariantTableSet(
                tables.csrOffset(), tables.csrCount(), new int[][]{tables.payload()},
                tables.bottomRawOffset(), tables.bottomRawCount(), tables.bottomRawPayload(),
                tables.stepToTableId(), tables.stepBoardIdx(),
                tables.breakArray(), tables.heuristicArray()));
    }

    /**
     * Uploads {@code numVariants} independently-jittered candidate-table sets -- call once per
     * batch, before {@link #runBlackwoodDfs}. Each variant lands in its own MAX_PAYLOAD_SIZE-sized
     * slice of {@code d_payload} (stride recorded in {@link #payloadStride}), so a thread can select
     * its own copy at runtime via {@code d_persistTableVariant} (see {@code tableVariant} in
     * SolveBlackwoodKernel.cu) with no risk of one variant's reads spilling into another's slice.
     *
     * <p>csrOffset, csrCount, and the bottomRaw/step/break/heuristic tables are geometry-only and
     * shared across variants (see {@link BwGpuTables.MultiVariantTableSet}'s own javadoc), so they
     * upload exactly once here regardless of how many payload variants there are.</p>
     */
    public void uploadTables(BwGpuTables.MultiVariantTableSet tables) {
        int numVariants = tables.payloadVariants().length;
        if (numVariants < 1) {
            throw new IllegalStateException("table set has no payload variants");
        }
        if (numVariants > MAX_TABLE_VARIANTS) {
            throw new IllegalStateException("numVariants " + numVariants
                    + " exceeds MAX_TABLE_VARIANTS=" + MAX_TABLE_VARIANTS);
        }
        int payloadLength = tables.payloadVariants()[0].length;
        if (payloadLength > MAX_PAYLOAD_SIZE) {
            throw new IllegalStateException("candidate payload size " + payloadLength
                    + " exceeds MAX_PAYLOAD_SIZE=" + MAX_PAYLOAD_SIZE + " -- bump the buffer (see BwGpuTablesTest for the real measured size)");
        }
        if (tables.bottomRawPayload().length + 23 > MAX_BOTTOM_PAYLOAD_SIZE) {   // the kernel adds an END record per left colour
            throw new IllegalStateException("bottomRawPayload size " + tables.bottomRawPayload().length
                    + " exceeds MAX_BOTTOM_PAYLOAD_SIZE=" + MAX_BOTTOM_PAYLOAD_SIZE + " -- bump the buffer");
        }
        // Validate every variant BEFORE touching the device, so a bad set cannot leave the
        // constants of the new tables paired with the payload of the old ones.
        for (int v = 0; v < numVariants; v++) {
            int len = tables.payloadVariants()[v].length;
            if (len != payloadLength) {
                throw new IllegalStateException("variant " + v + " has payload length " + len
                        + ", expected " + payloadLength + " -- all variants must be equal length (see BwGpuTables.buildVariants)");
            }
        }

        long csrBytes = (long) BwGpuTables.NUM_TABLES * BwGpuTables.KEY_SPACE * Sizeof.INT;
        uploadConstant("c_tableFormat", new int[]{BwGpuTables.TABLE_FORMAT}, Sizeof.INT);
        uploadConstant("c_csrOffset", tables.csrOffset(), csrBytes);
        uploadConstant("c_csrCount", tables.csrCount(), csrBytes);
        uploadConstant("c_bottomRawOffset", tables.bottomRawOffset(), 23L * Sizeof.INT);
        uploadConstant("c_bottomRawCount", tables.bottomRawCount(), 23L * Sizeof.INT);

        int[] paddedBottomPayload = Arrays.copyOf(tables.bottomRawPayload(), MAX_BOTTOM_PAYLOAD_SIZE);
        uploadConstant("c_bottomRawPayload", paddedBottomPayload, (long) MAX_BOTTOM_PAYLOAD_SIZE * Sizeof.INT);

        uploadConstant("c_stepToTableId", tables.stepToTableId(), 256L * Sizeof.INT);
        uploadConstant("c_stepBoardIdx", tables.stepBoardIdx(), 256L * Sizeof.INT);
        uploadConstant("c_breakArray", tables.breakArray(), 256L * Sizeof.INT);
        uploadConstant("c_heuristicArray", tables.heuristicArray(), 256L * Sizeof.INT);

        for (int v = 0; v < numVariants; v++) {
            int[] variant = tables.payloadVariants()[v];
            CUdeviceptr slice = d_payload.withByteOffset((long) v * MAX_PAYLOAD_SIZE * Sizeof.INT);
            cuMemcpyHtoD(slice, Pointer.to(variant), (long) variant.length * Sizeof.INT);
        }
        this.numTableVariants = numVariants;
        this.payloadStride = MAX_PAYLOAD_SIZE;
        // Persisted resume cursors and variant indices refer to the tables just replaced (and a
        // variant index can now be >= numVariants), so enforce the documented resetEpoch()
        // requirement here instead of trusting every caller to remember it.
        resetEpoch();
    }

    public record GpuResult(int newHighScore, boolean solved, long nodesTaken, int[] threadDepths) {
    }

    /**
     * What one launch handed back through the deep-board buffer.
     *
     * @param minDepth        the capture threshold the launch ran with
     * @param arrivals        forward steps that reached {@code minDepth} or deeper, including those past the
     *                        buffer's capacity (which were counted but not stored)
     * @param captured        boards actually stored, {@code min(arrivals, capacity)}
     * @param flat            {@code captured} consecutive blocks of {@link #DEEP_STRIDE} ints: 256 packed
     *                        candidate records, then the depth
     * @param arrivalsByDepth forward steps that reached depth {@link #DEEP_STATS_MIN} + i, for i = 0..7
     */
    public record DeepCapture(int minDepth, int arrivals, int captured, int[] flat, long[] arrivalsByDepth) {
        public int depthOf(int i) {
            return flat[i * DEEP_STRIDE + 256];
        }

        public int[] boardOf(int i) {
            return Arrays.copyOfRange(flat, i * DEEP_STRIDE, i * DEEP_STRIDE + 256);
        }

        /** Forward steps that reached {@code depth} or deeper (256 counts every deeper step too). */
        public long arrivalsAtOrAbove(int depth) {
            long sum = 0;
            for (int d = Math.max(depth, DEEP_STATS_MIN); d < DEEP_STATS_MIN + DEEP_STATS_SLOTS; d++) {
                sum += arrivalsByDepth[d - DEEP_STATS_MIN];
            }
            return sum;
        }
    }

    /**
     * Turns deep-board capture on ({@code minDepth > 0}) or off (0) for the following launches.
     * {@code capacity} is how many boards one launch may store, at most {@link #MAX_DEEP_CAPACITY};
     * beyond it arrivals are counted but not kept, so the caller should raise {@code minDepth}.
     */
    public void configureDeepCapture(int minDepth, int capacity) {
        if (minDepth < 0 || (minDepth > 0 && minDepth < DEEP_STATS_MIN)) {
            throw new IllegalArgumentException("minDepth must be 0 (off) or at least " + DEEP_STATS_MIN + ", was " + minDepth);
        }
        if (capacity < 1 || capacity > MAX_DEEP_CAPACITY) {
            throw new IllegalArgumentException("capacity must be 1.." + MAX_DEEP_CAPACITY + ", was " + capacity);
        }
        this.deepMinDepth = minDepth;
        this.deepCapacity = capacity;
    }

    /** The deep-board buffer of the most recent {@link #runBlackwoodDfs}, or null when capture was off. */
    public DeepCapture lastDeepCapture() {
        return lastDeepCapture;
    }

    /**
     * Launches one batch: {@code numThreads} threads, each advancing its own persistent Blackwood
     * attempt by up to {@code stepBudget} nodes. A thread that has no attempt in progress (first
     * launch, after {@link #resetEpoch()}, exhaustion, a solve, or the attempt node cap) starts a
     * fresh one; otherwise it resumes where the previous launch left off.
     * {@code bestBoardOut} (at least 256 ints) is only overwritten if
     * this launch found a new high score or a genuine full solve -- same out-parameter convention
     * as {@code GpuEngine.runDeepDfs}, so check {@code newHighScore > currentHighScore} or
     * {@code solved} before trusting its contents.
     */
    public GpuResult runBlackwoodDfs(long seedBase, long stepBudget, int numThreads,
                                      int currentHighScore, int[] bestBoardOut) {
        if (numThreads > MAX_THREADS) {
            throw new IllegalArgumentException("numThreads " + numThreads + " exceeds MAX_THREADS=" + MAX_THREADS);
        }
        if (numThreads < 1) {
            throw new IllegalArgumentException("numThreads must be >= 1, was " + numThreads);
        }
        if (bestBoardOut.length < 256) {
            // The device-to-host copy below writes 256 ints regardless of the array's real length.
            throw new IllegalArgumentException("bestBoardOut must hold 256 ints, was " + bestBoardOut.length);
        }
        if (payloadStride == 0) {
            throw new IllegalStateException("uploadTables must be called before runBlackwoodDfs");
        }

        cuMemcpyHtoD(d_gpuHighScore, Pointer.to(new int[]{currentHighScore}), Sizeof.INT);
        cuMemcpyHtoD(d_solvedFlag, Pointer.to(new int[]{0}), Sizeof.INT);
        cuMemcpyHtoD(d_totalNodes, Pointer.to(new long[]{0L}), Sizeof.LONG);
        cuMemcpyHtoD(d_threadDepths, Pointer.to(new int[numThreads]), (long) numThreads * Sizeof.INT);
        final int deepMin = deepMinDepth;
        final int deepCap = deepCapacity;
        if (deepMin > 0) {
            cuMemcpyHtoD(d_deepCount, Pointer.to(new int[]{0}), Sizeof.INT);
            cuMemcpyHtoD(d_deepArrivals, Pointer.to(new long[DEEP_STATS_SLOTS]), (long) DEEP_STATS_SLOTS * Sizeof.LONG);
        }

        Pointer[] params = {
                Pointer.to(d_payload),
                Pointer.to(new int[]{numTableVariants}),
                Pointer.to(new int[]{payloadStride}),
                Pointer.to(new long[]{seedBase}),
                Pointer.to(new long[]{stepBudget}),
                Pointer.to(new int[]{numThreads}),
                Pointer.to(d_gpuHighScore),
                Pointer.to(d_bestBoardOut),
                Pointer.to(d_solution),
                Pointer.to(d_solvedFlag),
                Pointer.to(d_totalNodes),
                Pointer.to(d_threadDepths),
                Pointer.to(d_persistBoard),
                Pointer.to(d_persistPieceIndexToTryNext),
                Pointer.to(d_persistCumulativeBreaks),
                Pointer.to(d_persistCumulativeHeuristicSideCount),
                Pointer.to(d_persistPieceUsedBits),
                Pointer.to(d_persistBsOffset),
                Pointer.to(d_persistBsCount),
                Pointer.to(d_persistBsPayload),
                Pointer.to(d_persistTableVariant),
                Pointer.to(d_persistRngState),
                Pointer.to(d_persistSolveIndex),
                Pointer.to(d_persistBestBoard),
                Pointer.to(d_persistBestPiecesPlaced),
                Pointer.to(d_needsInit),
                // The kernel can still resume attempts from saved boards, but this engine gives it none and has no way to: no boards, no
                // depths, 0 seeds, no pull-back, no fresh share, no counter. Every attempt starts from a random corner (decided 2026-12-04).
                Pointer.to(new long[]{0L}),
                Pointer.to(new long[]{0L}),
                Pointer.to(new int[]{0}),
                Pointer.to(new int[]{0}),
                Pointer.to(new int[]{0}),
                Pointer.to(new long[]{0L}),
                Pointer.to(d_deepBoards),
                Pointer.to(d_deepCount),
                Pointer.to(new int[]{deepMin}),
                Pointer.to(new int[]{deepCap}),
                Pointer.to(d_deepArrivals),
                Pointer.to(d_persistAttemptNodeCount),
                Pointer.to(new long[]{attemptNodeCap})
        };
        if (profilingEnabled) {
            // The instrumented kernel's one extra trailing parameter -- see the .cu's #ifdef block.
            params = Arrays.copyOf(params, params.length + 1);
            params[params.length - 1] = Pointer.to(d_profileCounters);
        }
        Pointer kernelParameters = Pointer.to(params);

        int blockSize = 256;
        int gridSize = (int) Math.ceil((double) numThreads / blockSize);
        CUfunction fn = sharedCacheEnabled ? blackwoodDfsSharedFunction : blackwoodDfsFunction;
        cuLaunchKernel(fn, gridSize, 1, 1, blockSize, 1, 1, 0, null, kernelParameters, null);
        cuCtxSynchronize();

        int[] resultHighScore = new int[1];
        long[] totalNodes = new long[1];
        int[] solved = new int[1];
        int[] threadDepths = new int[numThreads];

        cuMemcpyDtoH(Pointer.to(resultHighScore), d_gpuHighScore, Sizeof.INT);
        cuMemcpyDtoH(Pointer.to(totalNodes), d_totalNodes, Sizeof.LONG);
        cuMemcpyDtoH(Pointer.to(solved), d_solvedFlag, Sizeof.INT);
        cuMemcpyDtoH(Pointer.to(threadDepths), d_threadDepths, (long) numThreads * Sizeof.INT);

        if (resultHighScore[0] > currentHighScore) {
            cuMemcpyDtoH(Pointer.to(bestBoardOut), d_bestBoardOut, 256L * Sizeof.INT);
        }
        if (solved[0] == 1) {
            cuMemcpyDtoH(Pointer.to(bestBoardOut), d_solution, 256L * Sizeof.INT);
        }

        if (deepMin > 0) {
            int[] count = new int[1];
            long[] byDepth = new long[DEEP_STATS_SLOTS];
            cuMemcpyDtoH(Pointer.to(count), d_deepCount, Sizeof.INT);
            cuMemcpyDtoH(Pointer.to(byDepth), d_deepArrivals, (long) DEEP_STATS_SLOTS * Sizeof.LONG);
            int captured = Math.min(count[0], deepCap);
            int[] flat = new int[captured * DEEP_STRIDE];
            if (captured > 0) {
                cuMemcpyDtoH(Pointer.to(flat), d_deepBoards, (long) captured * DEEP_STRIDE * Sizeof.INT);
            }
            lastDeepCapture = new DeepCapture(deepMin, count[0], captured, flat, byDepth);
        } else {
            lastDeepCapture = null;
        }

        return new GpuResult(resultHighScore[0], solved[0] == 1, totalNodes[0], threadDepths);
    }
}
