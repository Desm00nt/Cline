package com.texasbar.registry;

import com.texasbar.TexasBarMod;
import com.texasbar.entity.BarNpc;
import net.minecraft.world.entity.EntityType;
import net.minecraft.world.entity.MobCategory;
import net.minecraftforge.registries.DeferredRegister;
import net.minecraftforge.registries.ForgeRegistries;
import net.minecraftforge.registries.RegistryObject;

public class ModEntities {
    public static final DeferredRegister<EntityType<?>> ENTITY_TYPES =
            DeferredRegister.create(ForgeRegistries.ENTITY_TYPES, TexasBarMod.MODID);

    /** Customers and staff of the bar (rendered as villagers). */
    public static final RegistryObject<EntityType<BarNpc>> BAR_NPC = ENTITY_TYPES.register("bar_npc",
            () -> EntityType.Builder.of(BarNpc::new, MobCategory.MISC)
                    .sized(0.6F, 1.95F)
                    .clientTrackingRange(10)
                    .build("bar_npc"));

    private ModEntities() {
    }
}
