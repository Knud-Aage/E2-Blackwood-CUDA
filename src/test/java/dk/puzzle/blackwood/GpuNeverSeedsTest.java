package dk.puzzle.blackwood;

import dk.puzzle.gpu.BlackwoodGpuEngine;
import org.junit.jupiter.api.Test;

import java.io.InputStream;
import java.lang.reflect.Method;
import java.nio.charset.StandardCharsets;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * The GPU solver must never start an attempt from a saved board: seeded runs gave less than half the boards of 14 conflicts or fewer per node.
 * Seeding took three parts: a class that reads saved boards, an engine method that hands them to the kernel, and settings in the runner that
 * switch it on. All three are gone, and this fails as soon as one of them comes back.
 */
class GpuNeverSeedsTest {

    // The names of everything a class calls and every string it uses stand in its class file.
    private static String classFile(Class<?> type) throws Exception {
        try (InputStream in = type.getResourceAsStream(type.getSimpleName() + ".class")) {
            return new String(in.readAllBytes(), StandardCharsets.ISO_8859_1);
        }
    }

    @Test
    void nothingReadsSavedBoardsAsSeeds() {
        assertThrows(ClassNotFoundException.class, () -> Class.forName("dk.puzzle.blackwood.BwSeedLoader"));
    }

    @Test
    void theEngineHasNoMethodThatTakesSeeds() throws Exception {
        for (Method m : Class.forName("dk.puzzle.gpu.BlackwoodGpuEngine", false, getClass().getClassLoader()).getDeclaredMethods()) {
            assertFalse(m.getName().toLowerCase().contains("seed"), "BlackwoodGpuEngine." + m.getName());
        }
        String engine = classFile(BlackwoodGpuEngine.class);
        assertTrue(engine.contains("cuLaunchKernel"), "the check must see the engine's own calls");
        assertFalse(engine.contains("numSeeds"), "the engine keeps a seed count");
    }

    @Test
    void theRunnerHasNoSeedingSwitch() throws Exception {
        String runner = classFile(BlackwoodGpuRunner.class);
        assertTrue(runner.contains("ETERNITY_GPU_NUM_THREADS"), "the check must see the runner's own settings");
        for (String gone : new String[]{"uploadSeeds", "BwSeedLoader", "ETERNITY_GPU_SEEDING", "ETERNITY_GPU_SEED_SAMPLING",
                "ETERNITY_GPU_BOUNDARY_RESTORE", "ETERNITY_GPU_FRESH_FRACTION", "ETERNITY_GPU_MAX_RETREAT"}) {
            assertFalse(runner.contains(gone), "BlackwoodGpuRunner has " + gone);
        }
    }
}
