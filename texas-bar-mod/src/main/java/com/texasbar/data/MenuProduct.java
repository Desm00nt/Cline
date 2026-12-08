package com.texasbar.data;

import com.texasbar.registry.ModItems;
import net.minecraft.network.chat.Component;
import net.minecraft.util.RandomSource;
import net.minecraft.world.Container;
import net.minecraft.world.item.Item;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.item.Items;

import net.minecraft.world.SimpleContainer;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Supplier;

/**
 * Everything a bar can sell. The same data is used by customers (to order) and by the staff (to cook).
 *
 * <p>The ingredient lists are flattened versions of the recipes for the player: drinks are brewed step
 * by step in a brewing stand ({@code com.texasbar.brewing.ModBrewing}), snacks are put together on the
 * crafting table and baked in a furnace (data/texasbar/recipes). The staff does the whole chain at once.</p>
 */
public enum MenuProduct {
    // A glass bottle in the stock stands for the water bottle of the brewing recipe.
    BEER("beer", () -> ModItems.BEER.get(), 6, true, 0, 1,
            List.of(() -> Items.WHEAT, () -> Items.GLASS_BOTTLE)),
    NACHOS("nachos", () -> ModItems.NACHOS.get(), 5, false, 0, 2,
            List.of(() -> Items.WHEAT, () -> Items.WHEAT, () -> Items.CARROT)),
    WHISKEY("whiskey", () -> ModItems.WHISKEY.get(), 14, true, 1, 1,
            List.of(() -> Items.WHEAT, () -> Items.GLASS_BOTTLE, () -> Items.BLAZE_POWDER)),
    BURGER("burger", () -> ModItems.BURGER.get(), 10, false, 1, 1,
            List.of(() -> Items.BREAD, () -> Items.BEEF, () -> Items.CARROT)),
    RIBS("ribs", () -> ModItems.RIBS.get(), 18, false, 2, 1,
            List.of(() -> Items.PORKCHOP, () -> Items.APPLE)),
    TEXAS_TEA("texas_tea", () -> ModItems.TEXAS_TEA.get(), 26, true, 3, 1,
            List.of(() -> Items.WHEAT, () -> Items.GLASS_BOTTLE, () -> Items.GLASS_BOTTLE,
                    () -> Items.SUGAR, () -> Items.BLAZE_POWDER));

    private final String id;
    private final Supplier<Item> itemSupplier;
    private final int price;
    private final boolean drink;
    private final int menuLevel;
    private final int outputCount;
    private final List<Supplier<Item>> ingredients;

    MenuProduct(String id, Supplier<Item> itemSupplier, int price, boolean drink, int menuLevel, int outputCount,
                List<Supplier<Item>> ingredients) {
        this.id = id;
        this.itemSupplier = itemSupplier;
        this.price = price;
        this.drink = drink;
        this.menuLevel = menuLevel;
        this.outputCount = outputCount;
        this.ingredients = ingredients;
    }

    public String id() {
        return this.id;
    }

    public Item item() {
        return this.itemSupplier.get();
    }

    public int price() {
        return this.price;
    }

    public boolean isDrink() {
        return this.drink;
    }

    /** Menu upgrade level that has to be bought before customers start ordering this product. */
    public int requiredMenuLevel() {
        return this.menuLevel;
    }

    public int outputCount() {
        return this.outputCount;
    }

    public Component displayName() {
        return Component.translatable("item.texasbar." + this.id);
    }

    public boolean canCraft(Container stock) {
        Map<Item, Integer> needed = new HashMap<>();
        for (Supplier<Item> ingredient : this.ingredients) {
            needed.merge(ingredient.get(), 1, Integer::sum);
        }
        for (Map.Entry<Item, Integer> entry : needed.entrySet()) {
            if (stock.countItem(entry.getKey()) < entry.getValue()) {
                return false;
            }
        }
        return true;
    }

    /**
     * Consumes the ingredients from the stock and adds the products. The change is applied on a copy first,
     * so nothing is lost when the ingredients are missing or the stock has no room for the result.
     * Returns {@code false} if nothing was crafted.
     */
    public boolean craft(Container stock) {
        SimpleContainer copy = new SimpleContainer(stock.getContainerSize());
        for (int i = 0; i < stock.getContainerSize(); i++) {
            copy.setItem(i, stock.getItem(i).copy());
        }
        for (Supplier<Item> ingredient : this.ingredients) {
            if (!removeOne(copy, ingredient.get())) {
                return false;
            }
        }
        if (!addTo(copy, new ItemStack(item(), this.outputCount))) {
            return false;
        }
        for (int i = 0; i < stock.getContainerSize(); i++) {
            stock.setItem(i, copy.getItem(i));
        }
        stock.setChanged();
        return true;
    }

    public static MenuProduct byName(String name) {
        if (name == null || name.isEmpty()) {
            return null;
        }
        for (MenuProduct product : values()) {
            if (product.name().equals(name)) {
                return product;
            }
        }
        return null;
    }

    /** Picks a random product that the bar is allowed to sell. Cheaper products are more popular. */
    public static MenuProduct pickRandom(RandomSource random, int menuLevel) {
        List<MenuProduct> available = new ArrayList<>();
        int totalWeight = 0;
        for (MenuProduct product : values()) {
            if (product.menuLevel <= menuLevel) {
                available.add(product);
                totalWeight += weight(product);
            }
        }
        if (available.isEmpty()) {
            return null;
        }
        int roll = random.nextInt(totalWeight);
        for (MenuProduct product : available) {
            roll -= weight(product);
            if (roll < 0) {
                return product;
            }
        }
        return available.get(available.size() - 1);
    }

    private static int weight(MenuProduct product) {
        return Math.max(1, 30 - product.price / 2);
    }

    /** Removes a single item of the given type from the container. */
    public static boolean removeOne(Container container, Item item) {
        for (int i = 0; i < container.getContainerSize(); i++) {
            ItemStack stack = container.getItem(i);
            if (stack.is(item)) {
                stack.shrink(1);
                if (stack.isEmpty()) {
                    container.setItem(i, ItemStack.EMPTY);
                }
                container.setChanged();
                return true;
            }
        }
        return false;
    }

    /** Adds the stack to the container, merging with existing stacks first. Returns {@code true} if everything fit. */
    public static boolean addTo(Container container, ItemStack stack) {
        int remaining = stack.getCount();
        for (int i = 0; i < container.getContainerSize() && remaining > 0; i++) {
            ItemStack existing = container.getItem(i);
            if (!existing.isEmpty() && ItemStack.isSameItem(existing, stack)
                    && existing.getCount() < existing.getMaxStackSize()) {
                int add = Math.min(remaining, existing.getMaxStackSize() - existing.getCount());
                existing.grow(add);
                remaining -= add;
            }
        }
        for (int i = 0; i < container.getContainerSize() && remaining > 0; i++) {
            if (container.getItem(i).isEmpty()) {
                int add = Math.min(remaining, stack.getMaxStackSize());
                ItemStack copy = stack.copy();
                copy.setCount(add);
                container.setItem(i, copy);
                remaining -= add;
            }
        }
        container.setChanged();
        return remaining == 0;
    }
}
