package com.texasbar.registry;

import com.texasbar.TexasBarMod;
import com.texasbar.block.BarBlockEntity;
import net.minecraft.world.level.block.entity.BlockEntityType;
import net.minecraftforge.registries.DeferredRegister;
import net.minecraftforge.registries.ForgeRegistries;
import net.minecraftforge.registries.RegistryObject;

public class ModBlockEntities {
    public static final DeferredRegister<BlockEntityType<?>> BLOCK_ENTITIES =
            DeferredRegister.create(ForgeRegistries.BLOCK_ENTITY_TYPES, TexasBarMod.MODID);

    public static final RegistryObject<BlockEntityType<BarBlockEntity>> BAR_COUNTER =
            BLOCK_ENTITIES.register("bar_counter",
                    () -> BlockEntityType.Builder.of(BarBlockEntity::new, ModBlocks.BAR_COUNTER.get()).build(null));

    private ModBlockEntities() {
    }
}
