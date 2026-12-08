package com.texasbar;

import net.minecraftforge.common.ForgeConfigSpec;

/**
 * Common configuration of the mod (file: config/texasbar-common.toml).
 */
public class Config {
    private static final ForgeConfigSpec.Builder BUILDER = new ForgeConfigSpec.Builder();

    public static final ForgeConfigSpec.BooleanValue ENABLE_CUSTOMERS = BUILDER
            .comment("Разрешить посетителям приходить в бары / Let customers visit bars")
            .define("enableCustomers", true);

    public static final ForgeConfigSpec.DoubleValue SPAWN_RATE_MULTIPLIER = BUILDER
            .comment("Множитель интервала между посетителями (меньше — чаще) / Multiplier for the customer spawn interval (lower = more customers)")
            .defineInRange("spawnRateMultiplier", 1.0D, 0.1D, 10.0D);

    public static final ForgeConfigSpec.DoubleValue ROWDY_CHANCE = BUILDER
            .comment("Шанс появления дебошира (0..1) / Chance of a rowdy customer showing up (0..1)")
            .defineInRange("rowdyChance", 0.12D, 0.0D, 1.0D);

    public static final ForgeConfigSpec.IntValue STARTING_CASH = BUILDER
            .comment("Стартовый капитал нового бара ($) / Starting cash of a newly opened bar ($)")
            .defineInRange("startingCash", 0, 0, 1000000);

    public static final ForgeConfigSpec SPEC = BUILDER.build();

    private Config() {
    }
}
