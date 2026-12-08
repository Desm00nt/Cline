package com.texasbar;

import com.mojang.logging.LogUtils;
import com.texasbar.brewing.ModBrewing;
import com.texasbar.entity.BarNpc;
import com.texasbar.registry.ModBlockEntities;
import com.texasbar.registry.ModBlocks;
import com.texasbar.registry.ModCreativeTabs;
import com.texasbar.registry.ModEntities;
import com.texasbar.registry.ModItems;
import com.texasbar.registry.ModMenus;
import net.minecraftforge.event.entity.EntityAttributeCreationEvent;
import net.minecraftforge.eventbus.api.IEventBus;
import net.minecraftforge.fml.ModLoadingContext;
import net.minecraftforge.fml.common.Mod;
import net.minecraftforge.fml.config.ModConfig;
import net.minecraftforge.fml.event.lifecycle.FMLCommonSetupEvent;
import net.minecraftforge.fml.javafmlmod.FMLJavaModLoadingContext;
import org.slf4j.Logger;

/**
 * Texas Bar — a small business-sim mini game for Minecraft 1.20.1 (Forge).
 *
 * <p>The player places a bar counter, villagers come to the bar as customers, order drinks and snacks,
 * and pay in dollars. The money can be spent on staff (bartender, cook, waiter, bouncer) and on
 * upgrades (seats, advertising, interior, menu, music).</p>
 */
@Mod(TexasBarMod.MODID)
public class TexasBarMod {
    public static final String MODID = "texasbar";
    public static final Logger LOGGER = LogUtils.getLogger();

    public TexasBarMod() {
        IEventBus modEventBus = FMLJavaModLoadingContext.get().getModEventBus();

        ModBlocks.BLOCKS.register(modEventBus);
        ModItems.ITEMS.register(modEventBus);
        ModBlockEntities.BLOCK_ENTITIES.register(modEventBus);
        ModEntities.ENTITY_TYPES.register(modEventBus);
        ModMenus.MENUS.register(modEventBus);
        ModCreativeTabs.CREATIVE_TABS.register(modEventBus);

        modEventBus.addListener(this::registerAttributes);
        modEventBus.addListener(this::commonSetup);

        ModLoadingContext.get().registerConfig(ModConfig.Type.COMMON, Config.SPEC);
    }

    private void commonSetup(final FMLCommonSetupEvent event) {
        event.enqueueWork(ModBrewing::register);
    }

    private void registerAttributes(final EntityAttributeCreationEvent event) {
        event.put(ModEntities.BAR_NPC.get(), BarNpc.createAttributes().build());
    }
}
