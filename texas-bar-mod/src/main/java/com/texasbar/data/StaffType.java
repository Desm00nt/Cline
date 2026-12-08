package com.texasbar.data;

import net.minecraft.world.entity.npc.VillagerProfession;

/**
 * Employees that can be hired for a bar.
 */
public enum StaffType {
    /** Serves drinks automatically. */
    BARTENDER("bartender", 120, 3, VillagerProfession.FARMER),
    /** Serves snacks automatically. */
    COOK("cook", 150, 3, VillagerProfession.BUTCHER),
    /** Serves anything, speeds up the service and increases tips. */
    WAITER("waiter", 100, 3, VillagerProfession.LIBRARIAN),
    /** Throws out rowdy customers and keeps the guests calm. */
    BOUNCER("bouncer", 180, 3, VillagerProfession.WEAPONSMITH);

    private final String id;
    private final int baseCost;
    private final int max;
    private final VillagerProfession profession;

    StaffType(String id, int baseCost, int max, VillagerProfession profession) {
        this.id = id;
        this.baseCost = baseCost;
        this.max = max;
        this.profession = profession;
    }

    public String id() {
        return this.id;
    }

    public int max() {
        return this.max;
    }

    public VillagerProfession profession() {
        return this.profession;
    }

    /** Price of the next hire when {@code hired} employees of this type are already working. */
    public int nextCost(int hired) {
        return (int) Math.round(this.baseCost * Math.pow(1.6D, hired));
    }

    public String translationKey() {
        return "staff.texasbar." + this.id;
    }

    public String descriptionKey() {
        return "staff.texasbar." + this.id + ".desc";
    }
}
