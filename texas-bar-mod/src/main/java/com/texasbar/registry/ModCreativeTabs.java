package com.texasbar.registry;

import com.texasbar.TexasBarMod;
import net.minecraft.core.registries.Registries;
import net.minecraft.network.chat.Component;
import net.minecraft.world.item.CreativeModeTab;
import net.minecraft.world.item.ItemStack;
import net.minecraftforge.registries.DeferredRegister;
import net.minecraftforge.registries.RegistryObject;

public class ModCreativeTabs {
    public static final DeferredRegister<CreativeModeTab> CREATIVE_TABS =
            DeferredRegister.create(Registries.CREATIVE_MODE_TAB, TexasBarMod.MODID);

    public static final RegistryObject<CreativeModeTab> TEXAS_BAR = CREATIVE_TABS.register("texas_bar",
            () -> CreativeModeTab.builder()
                    .title(Component.translatable("itemGroup.texasbar"))
                    .icon(() -> new ItemStack(ModItems.BEER.get()))
                    .displayItems((parameters, output) -> {
                        output.accept(ModItems.BAR_COUNTER_ITEM.get());
                        output.accept(ModItems.DOLLAR.get());
                        output.accept(ModItems.BEER.get());
                        output.accept(ModItems.WHISKEY.get());
                        output.accept(ModItems.TEXAS_TEA.get());
                        output.accept(ModItems.NACHOS.get());
                        output.accept(ModItems.BURGER.get());
                        output.accept(ModItems.RIBS.get());
                        output.accept(ModItems.SWEET_TEA.get());
                        output.accept(ModItems.RAW_NACHOS.get());
                        output.accept(ModItems.RAW_BURGER.get());
                        output.accept(ModItems.RAW_RIBS.get());
                    })
                    .build());

    private ModCreativeTabs() {
    }
}
