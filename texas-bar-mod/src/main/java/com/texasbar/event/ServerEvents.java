package com.texasbar.event;

import com.texasbar.TexasBarMod;
import com.texasbar.bar.BarManager;
import com.texasbar.command.TexasBarCommand;
import net.minecraft.server.level.ServerLevel;
import net.minecraftforge.event.RegisterCommandsEvent;
import net.minecraftforge.event.TickEvent;
import net.minecraftforge.eventbus.api.SubscribeEvent;
import net.minecraftforge.fml.common.Mod;

@Mod.EventBusSubscriber(modid = TexasBarMod.MODID)
public class ServerEvents {
    @SubscribeEvent
    public static void onLevelTick(TickEvent.LevelTickEvent event) {
        if (event.phase != TickEvent.Phase.END || !(event.level instanceof ServerLevel serverLevel)) {
            return;
        }
        BarManager.tickLevel(serverLevel);
    }

    @SubscribeEvent
    public static void registerCommands(RegisterCommandsEvent event) {
        TexasBarCommand.register(event.getDispatcher());
    }

    private ServerEvents() {
    }
}
