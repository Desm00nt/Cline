package com.texasbar.brewing;

import com.texasbar.registry.ModItems;
import net.minecraft.world.item.Item;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.item.Items;
import net.minecraft.world.item.alchemy.PotionUtils;
import net.minecraft.world.item.alchemy.Potions;
import net.minecraft.world.item.crafting.Ingredient;
import net.minecraftforge.common.brewing.BrewingRecipeRegistry;
import net.minecraftforge.common.brewing.IBrewingRecipe;

/**
 * Recipes of the brewing stand: the drinks of the bar are brewed like potions.
 *
 * <ul>
 *     <li>water bottle + wheat → beer;</li>
 *     <li>beer + blaze powder → whiskey;</li>
 *     <li>water bottle + sugar → sweet tea;</li>
 *     <li>sweet tea + whiskey → Texas tea.</li>
 * </ul>
 *
 * <p>The recipes are registered in the common setup, so that both the server and the client know
 * which items may be put into a brewing stand.</p>
 */
public final class ModBrewing {
    public static void register() {
        addWaterRecipe(Items.WHEAT, ModItems.BEER.get());
        addWaterRecipe(Items.SUGAR, ModItems.SWEET_TEA.get());
        addRecipe(ModItems.BEER.get(), Items.BLAZE_POWDER, ModItems.WHISKEY.get());
        addRecipe(ModItems.SWEET_TEA.get(), ModItems.WHISKEY.get(), ModItems.TEXAS_TEA.get());
    }

    private static void addWaterRecipe(Item ingredient, Item output) {
        BrewingRecipeRegistry.addRecipe(new WaterBottleRecipe(Ingredient.of(ingredient), new ItemStack(output)));
    }

    private static void addRecipe(Item input, Item ingredient, Item output) {
        BrewingRecipeRegistry.addRecipe(Ingredient.of(input), Ingredient.of(ingredient), new ItemStack(output));
    }

    private ModBrewing() {
    }

    /** Turns a water bottle into a drink; all other potions are left to the vanilla recipes. */
    private static class WaterBottleRecipe implements IBrewingRecipe {
        private final Ingredient ingredient;
        private final ItemStack output;

        private WaterBottleRecipe(Ingredient ingredient, ItemStack output) {
            this.ingredient = ingredient;
            this.output = output;
        }

        @Override
        public boolean isInput(ItemStack input) {
            return input.is(Items.POTION) && PotionUtils.getPotion(input) == Potions.WATER;
        }

        @Override
        public boolean isIngredient(ItemStack ingredient) {
            return this.ingredient.test(ingredient);
        }

        @Override
        public ItemStack getOutput(ItemStack input, ItemStack ingredient) {
            return isInput(input) && isIngredient(ingredient) ? this.output.copy() : ItemStack.EMPTY;
        }
    }
}
