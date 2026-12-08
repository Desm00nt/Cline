package com.texasbar.data;

/**
 * Permanent improvements that can be bought for a bar.
 */
public enum UpgradeType {
    /** More seats: +2 customers at a time per level. */
    SEATS("seats", 80, 4),
    /** Advertising: customers arrive more often. */
    ADS("advertising", 100, 4),
    /** Interior: bigger tips. */
    INTERIOR("interior", 140, 4),
    /** Menu: unlocks new drinks and snacks. */
    MENU("menu", 200, 3),
    /** Music: keeps the party going and makes guests order again. */
    MUSIC("music", 160, 3);

    private final String id;
    private final int baseCost;
    private final int maxLevel;

    UpgradeType(String id, int baseCost, int maxLevel) {
        this.id = id;
        this.baseCost = baseCost;
        this.maxLevel = maxLevel;
    }

    public String id() {
        return this.id;
    }

    public int maxLevel() {
        return this.maxLevel;
    }

    /** Price of the next level when the current level is {@code level}. */
    public int nextCost(int level) {
        return this.baseCost * (level + 1);
    }

    public String translationKey() {
        return "upgrade.texasbar." + this.id;
    }

    public String descriptionKey() {
        return "upgrade.texasbar." + this.id + ".desc";
    }
}
