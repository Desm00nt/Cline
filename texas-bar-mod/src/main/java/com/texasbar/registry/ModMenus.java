package com.texasbar.registry;

import com.texasbar.TexasBarMod;
import com.texasbar.menu.BarMenu;
import net.minecraft.world.inventory.MenuType;
import net.minecraftforge.common.extensions.IForgeMenuType;
import net.minecraftforge.registries.DeferredRegister;
import net.minecraftforge.registries.ForgeRegistries;
import net.minecraftforge.registries.RegistryObject;

public class ModMenus {
    public static final DeferredRegister<MenuType<?>> MENUS =
            DeferredRegister.create(ForgeRegistries.MENU_TYPES, TexasBarMod.MODID);

    public static final RegistryObject<MenuType<BarMenu>> BAR_MENU = MENUS.register("bar_menu",
            () -> IForgeMenuType.create(BarMenu::new));

    private ModMenus() {
    }
}
