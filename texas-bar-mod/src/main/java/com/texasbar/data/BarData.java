package com.texasbar.data;

import com.texasbar.Config;
import net.minecraft.core.BlockPos;
import net.minecraft.nbt.CompoundTag;

import java.util.EnumMap;

/**
 * All the numbers of a single bar. Stored in {@link BarSavedData}.
 */
public class BarData {
    public static final int MAX_REPUTATION = 100;
    public static final int MAX_PARTY = 100;

    private final BlockPos pos;

    private int cash;
    private int reputation = 50;
    private int party = 20;
    private boolean open = true;
    private int servedTotal;
    private int lostTotal;

    // All timers below are advanced once per second by BarManager, so they count seconds, not ticks.
    private int spawnTimer = 15;
    private int serveCooldown;
    private int productionTimer = 5;
    private int decayTimer;
    private int musicTimer;
    private boolean rowdyPresent;

    private final EnumMap<UpgradeType, Integer> upgrades = new EnumMap<>(UpgradeType.class);
    private final EnumMap<StaffType, Integer> staff = new EnumMap<>(StaffType.class);

    public BarData(BlockPos pos) {
        this.pos = pos.immutable();
        for (UpgradeType type : UpgradeType.values()) {
            this.upgrades.put(type, 0);
        }
        for (StaffType type : StaffType.values()) {
            this.staff.put(type, 0);
        }
    }

    public BlockPos getPos() {
        return this.pos;
    }

    // ---- Money ----

    public int getCash() {
        return this.cash;
    }

    public void setCash(int cash) {
        this.cash = Math.max(0, cash);
    }

    public void addCash(int amount) {
        this.cash = Math.max(0, this.cash + amount);
    }

    public boolean spend(int amount) {
        if (this.cash < amount) {
            return false;
        }
        this.cash -= amount;
        return true;
    }

    // ---- Reputation and party ----

    public int getReputation() {
        return this.reputation;
    }

    public void addReputation(int amount) {
        this.reputation = Math.max(0, Math.min(MAX_REPUTATION, this.reputation + amount));
    }

    public int getParty() {
        return this.party;
    }

    public void addParty(int amount) {
        this.party = Math.max(0, Math.min(MAX_PARTY, this.party + amount));
    }

    // ---- State ----

    public boolean isOpen() {
        return this.open;
    }

    public void setOpen(boolean open) {
        this.open = open;
    }

    public int getServedTotal() {
        return this.servedTotal;
    }

    public void incServed() {
        this.servedTotal++;
    }

    public int getLostTotal() {
        return this.lostTotal;
    }

    public void incLost() {
        this.lostTotal++;
    }

    public boolean isRowdyPresent() {
        return this.rowdyPresent;
    }

    public void setRowdyPresent(boolean rowdyPresent) {
        this.rowdyPresent = rowdyPresent;
    }

    // ---- Upgrades and staff ----

    public int getLevel(UpgradeType type) {
        return this.upgrades.getOrDefault(type, 0);
    }

    public void setLevel(UpgradeType type, int level) {
        this.upgrades.put(type, Math.max(0, Math.min(type.maxLevel(), level)));
    }

    public int getStaff(StaffType type) {
        return this.staff.getOrDefault(type, 0);
    }

    public void setStaff(StaffType type, int count) {
        this.staff.put(type, Math.max(0, Math.min(type.max(), count)));
    }

    // ---- Derived values and timers ----

    /** How many customers can be in the bar at the same time. */
    public int getCapacity() {
        return 2 + getLevel(UpgradeType.SEATS) * 2;
    }

    /** Average number of seconds between two customers. */
    public int getSpawnIntervalSeconds() {
        double seconds = Math.max(3.0D, (15.0D - getLevel(UpgradeType.ADS) * 2.5D) * (1.3D - getReputation() / 200.0D));
        return Math.max(3, (int) Math.round(seconds * Config.SPAWN_RATE_MULTIPLIER.get()));
    }

    public boolean tickSpawnTimer() {
        if (--this.spawnTimer > 0) {
            return false;
        }
        this.spawnTimer = getSpawnIntervalSeconds();
        return true;
    }

    /** Shortens a pending production cycle so that newly hired staff start working quickly. */
    public void clampProductionTimer(int seconds) {
        this.productionTimer = Math.min(this.productionTimer, Math.max(2, seconds));
    }

    public boolean tickProductionTimer(int seconds) {
        if (--this.productionTimer > 0) {
            return false;
        }
        this.productionTimer = Math.max(2, seconds);
        return true;
    }

    public boolean tickDecayTimer() {
        if (++this.decayTimer < 120) {
            return false;
        }
        this.decayTimer = 0;
        return true;
    }

    public boolean tickMusicTimer() {
        if (++this.musicTimer < 40) {
            return false;
        }
        this.musicTimer = 0;
        return true;
    }

    public int getServeCooldown() {
        return this.serveCooldown;
    }

    public void setServeCooldown(int seconds) {
        this.serveCooldown = Math.max(0, seconds);
    }

    public void decServeCooldown() {
        if (this.serveCooldown > 0) {
            this.serveCooldown--;
        }
    }

    // ---- Serialization ----

    public CompoundTag save() {
        CompoundTag tag = new CompoundTag();
        tag.putInt("Cash", this.cash);
        tag.putInt("Reputation", this.reputation);
        tag.putInt("Party", this.party);
        tag.putBoolean("Open", this.open);
        tag.putInt("Served", this.servedTotal);
        tag.putInt("Lost", this.lostTotal);

        CompoundTag upgradeTag = new CompoundTag();
        for (UpgradeType type : UpgradeType.values()) {
            upgradeTag.putInt(type.name(), getLevel(type));
        }
        tag.put("Upgrades", upgradeTag);

        CompoundTag staffTag = new CompoundTag();
        for (StaffType type : StaffType.values()) {
            staffTag.putInt(type.name(), getStaff(type));
        }
        tag.put("Staff", staffTag);
        return tag;
    }

    public static BarData load(BlockPos pos, CompoundTag tag) {
        BarData data = new BarData(pos);
        data.cash = tag.getInt("Cash");
        data.reputation = clamp(tag.getInt("Reputation"), 0, MAX_REPUTATION);
        data.party = clamp(tag.getInt("Party"), 0, MAX_PARTY);
        data.open = !tag.contains("Open") || tag.getBoolean("Open");
        data.servedTotal = tag.getInt("Served");
        data.lostTotal = tag.getInt("Lost");

        CompoundTag upgradeTag = tag.getCompound("Upgrades");
        for (UpgradeType type : UpgradeType.values()) {
            data.setLevel(type, upgradeTag.getInt(type.name()));
        }
        CompoundTag staffTag = tag.getCompound("Staff");
        for (StaffType type : StaffType.values()) {
            data.setStaff(type, staffTag.getInt(type.name()));
        }
        return data;
    }

    private static int clamp(int value, int min, int max) {
        return Math.max(min, Math.min(max, value));
    }
}
