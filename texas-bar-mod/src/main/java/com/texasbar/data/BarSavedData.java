package com.texasbar.data;

import net.minecraft.core.BlockPos;
import net.minecraft.nbt.CompoundTag;
import net.minecraft.nbt.ListTag;
import net.minecraft.nbt.Tag;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.level.saveddata.SavedData;

import java.util.ArrayList;
import java.util.Collection;
import java.util.HashMap;
import java.util.Map;

/**
 * World-level storage of all bars (one {@link BarData} per bar counter).
 */
public class BarSavedData extends SavedData {
    private static final String FILE_ID = "texasbar_bars";

    private final Map<BlockPos, BarData> bars = new HashMap<>();

    public BarSavedData() {
    }

    public static BarSavedData get(ServerLevel level) {
        return level.getDataStorage().computeIfAbsent(BarSavedData::load, BarSavedData::new, FILE_ID);
    }

    public static BarSavedData load(CompoundTag tag) {
        BarSavedData data = new BarSavedData();
        ListTag list = tag.getList("Bars", Tag.TAG_COMPOUND);
        for (int i = 0; i < list.size(); i++) {
            CompoundTag barTag = list.getCompound(i);
            BlockPos pos = BlockPos.of(barTag.getLong("Pos"));
            data.bars.put(pos, BarData.load(pos, barTag));
        }
        return data;
    }

    @Override
    public CompoundTag save(CompoundTag tag) {
        ListTag list = new ListTag();
        for (BarData bar : this.bars.values()) {
            CompoundTag barTag = bar.save();
            barTag.putLong("Pos", bar.getPos().asLong());
            list.add(barTag);
        }
        tag.put("Bars", list);
        return tag;
    }

    public BarData getBar(BlockPos pos) {
        return this.bars.get(pos);
    }

    public BarData getOrCreateBar(BlockPos pos) {
        BarData bar = this.bars.get(pos);
        if (bar == null) {
            bar = new BarData(pos);
            this.bars.put(pos.immutable(), bar);
            setDirty();
        }
        return bar;
    }

    public void removeBar(BlockPos pos) {
        if (this.bars.remove(pos) != null) {
            setDirty();
        }
    }

    /** A snapshot of all bars, safe to iterate while bars are being removed. */
    public Collection<BarData> getBars() {
        return new ArrayList<>(this.bars.values());
    }
}
