package com.texasbar.client;

import net.minecraft.client.renderer.entity.EntityRendererProvider;
import net.minecraft.client.renderer.entity.VillagerRenderer;

/**
 * Bar NPCs use the vanilla villager model and the profession clothes chosen by their data.
 */
public class BarNpcRenderer extends VillagerRenderer {
    public BarNpcRenderer(EntityRendererProvider.Context context) {
        super(context);
    }
}
