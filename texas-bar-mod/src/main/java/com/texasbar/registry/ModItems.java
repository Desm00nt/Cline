package com.texasbar.registry;

import com.texasbar.TexasBarMod;
import net.minecraft.ChatFormatting;
import net.minecraft.network.chat.Component;
import net.minecraft.world.effect.MobEffectInstance;
import net.minecraft.world.effect.MobEffects;
import net.minecraft.world.food.FoodProperties;
import net.minecraft.world.item.BlockItem;
import net.minecraft.world.item.Item;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.item.Rarity;
import net.minecraft.world.item.TooltipFlag;
import net.minecraft.world.level.Level;
import net.minecraftforge.registries.DeferredRegister;
import net.minecraftforge.registries.ForgeRegistries;
import net.minecraftforge.registries.RegistryObject;

import javax.annotation.Nullable;

import java.util.List;

public class ModItems {
    public static final DeferredRegister<Item> ITEMS =
            DeferredRegister.create(ForgeRegistries.ITEMS, TexasBarMod.MODID);

    public static final RegistryObject<Item> BAR_COUNTER_ITEM = ITEMS.register("bar_counter",
            () -> new BlockItem(ModBlocks.BAR_COUNTER.get(), new Item.Properties()));

    /** The currency of the mini game. */
    public static final RegistryObject<Item> DOLLAR = ITEMS.register("dollar",
            () -> new Item(new Item.Properties().stacksTo(64).rarity(Rarity.UNCOMMON)));

    // ---- Drinks (brewed in a brewing stand) ----
    public static final RegistryObject<Item> BEER = ITEMS.register("beer",
            () -> food(new FoodProperties.Builder()
                    .nutrition(2).saturationMod(0.2F).alwaysEat()
                    .effect(() -> new MobEffectInstance(MobEffects.CONFUSION, 160, 0), 0.35F)
                    .build(), "beer"));

    public static final RegistryObject<Item> WHISKEY = ITEMS.register("whiskey",
            () -> food(new FoodProperties.Builder()
                    .nutrition(1).saturationMod(0.1F).alwaysEat()
                    .effect(() -> new MobEffectInstance(MobEffects.CONFUSION, 300, 0), 0.6F)
                    .effect(() -> new MobEffectInstance(MobEffects.DAMAGE_RESISTANCE, 300, 0), 0.5F)
                    .build(), "whiskey"));

    /** The base of the Texas tea: brewed from a water bottle and sugar. */
    public static final RegistryObject<Item> SWEET_TEA = ITEMS.register("sweet_tea",
            () -> food(new FoodProperties.Builder()
                    .nutrition(1).saturationMod(0.1F).alwaysEat()
                    .build(), "sweet_tea"));

    public static final RegistryObject<Item> TEXAS_TEA = ITEMS.register("texas_tea",
            () -> food(new FoodProperties.Builder()
                    .nutrition(2).saturationMod(0.2F).alwaysEat()
                    .effect(() -> new MobEffectInstance(MobEffects.CONFUSION, 400, 1), 0.8F)
                    .effect(() -> new MobEffectInstance(MobEffects.DAMAGE_RESISTANCE, 400, 0), 0.7F)
                    .effect(() -> new MobEffectInstance(MobEffects.GLOWING, 400, 0), 0.5F)
                    .build(), "texas_tea"));

    // ---- Snacks (baked in a furnace) ----
    public static final RegistryObject<Item> NACHOS = ITEMS.register("nachos",
            () -> food(new FoodProperties.Builder()
                    .nutrition(4).saturationMod(0.4F)
                    .build(), "nachos"));

    public static final RegistryObject<Item> BURGER = ITEMS.register("burger",
            () -> food(new FoodProperties.Builder()
                    .nutrition(8).saturationMod(0.8F).meat()
                    .build(), "burger"));

    public static final RegistryObject<Item> RIBS = ITEMS.register("ribs",
            () -> food(new FoodProperties.Builder()
                    .nutrition(10).saturationMod(1.0F).meat()
                    .effect(() -> new MobEffectInstance(MobEffects.REGENERATION, 200, 0), 0.5F)
                    .build(), "ribs"));

    // ---- Raw snacks (put together on the crafting table, baked in a furnace) ----
    public static final RegistryObject<Item> RAW_NACHOS = ITEMS.register("raw_nachos",
            () -> ingredient("raw_nachos"));

    public static final RegistryObject<Item> RAW_BURGER = ITEMS.register("raw_burger",
            () -> ingredient("raw_burger"));

    public static final RegistryObject<Item> RAW_RIBS = ITEMS.register("raw_ribs",
            () -> ingredient("raw_ribs"));

    private static Item food(FoodProperties properties, String id) {
        return new HintItem(new Item.Properties().stacksTo(16).food(properties), id);
    }

    private static Item ingredient(String id) {
        return new HintItem(new Item.Properties(), id);
    }

    private ModItems() {
    }

    /** An item that shows how it is made in its tooltip. */
    private static class HintItem extends Item {
        private final String hintKey;

        private HintItem(Properties properties, String id) {
            super(properties);
            this.hintKey = "tooltip.texasbar." + id;
        }

        @Override
        public void appendHoverText(ItemStack stack, @Nullable Level level, List<Component> tooltip, TooltipFlag flag) {
            tooltip.add(Component.translatable(this.hintKey).withStyle(ChatFormatting.GRAY));
        }
    }
}
