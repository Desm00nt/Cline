package com.texasbar.registry;

import com.texasbar.TexasBarMod;
import net.minecraft.world.effect.MobEffectInstance;
import net.minecraft.world.effect.MobEffects;
import net.minecraft.world.food.FoodProperties;
import net.minecraft.world.item.BlockItem;
import net.minecraft.world.item.Item;
import net.minecraft.world.item.Rarity;
import net.minecraftforge.registries.DeferredRegister;
import net.minecraftforge.registries.ForgeRegistries;
import net.minecraftforge.registries.RegistryObject;

public class ModItems {
    public static final DeferredRegister<Item> ITEMS =
            DeferredRegister.create(ForgeRegistries.ITEMS, TexasBarMod.MODID);

    public static final RegistryObject<Item> BAR_COUNTER_ITEM = ITEMS.register("bar_counter",
            () -> new BlockItem(ModBlocks.BAR_COUNTER.get(), new Item.Properties()));

    /** The currency of the mini game. */
    public static final RegistryObject<Item> DOLLAR = ITEMS.register("dollar",
            () -> new Item(new Item.Properties().stacksTo(64).rarity(Rarity.UNCOMMON)));

    // ---- Drinks ----
    public static final RegistryObject<Item> BEER = ITEMS.register("beer",
            () -> food(new FoodProperties.Builder()
                    .nutrition(2).saturationMod(0.2F).alwaysEat()
                    .effect(() -> new MobEffectInstance(MobEffects.CONFUSION, 160, 0), 0.35F)
                    .build()));

    public static final RegistryObject<Item> WHISKEY = ITEMS.register("whiskey",
            () -> food(new FoodProperties.Builder()
                    .nutrition(1).saturationMod(0.1F).alwaysEat()
                    .effect(() -> new MobEffectInstance(MobEffects.CONFUSION, 300, 0), 0.6F)
                    .effect(() -> new MobEffectInstance(MobEffects.DAMAGE_RESISTANCE, 300, 0), 0.5F)
                    .build()));

    public static final RegistryObject<Item> TEXAS_TEA = ITEMS.register("texas_tea",
            () -> food(new FoodProperties.Builder()
                    .nutrition(2).saturationMod(0.2F).alwaysEat()
                    .effect(() -> new MobEffectInstance(MobEffects.CONFUSION, 400, 1), 0.8F)
                    .effect(() -> new MobEffectInstance(MobEffects.DAMAGE_RESISTANCE, 400, 0), 0.7F)
                    .effect(() -> new MobEffectInstance(MobEffects.GLOWING, 400, 0), 0.5F)
                    .build()));

    // ---- Snacks ----
    public static final RegistryObject<Item> NACHOS = ITEMS.register("nachos",
            () -> food(new FoodProperties.Builder()
                    .nutrition(4).saturationMod(0.4F)
                    .build()));

    public static final RegistryObject<Item> BURGER = ITEMS.register("burger",
            () -> food(new FoodProperties.Builder()
                    .nutrition(8).saturationMod(0.8F).meat()
                    .build()));

    public static final RegistryObject<Item> RIBS = ITEMS.register("ribs",
            () -> food(new FoodProperties.Builder()
                    .nutrition(10).saturationMod(1.0F).meat()
                    .effect(() -> new MobEffectInstance(MobEffects.REGENERATION, 200, 0), 0.5F)
                    .build()));

    private static Item food(FoodProperties properties) {
        return new Item(new Item.Properties().stacksTo(16).food(properties));
    }

    private ModItems() {
    }
}
