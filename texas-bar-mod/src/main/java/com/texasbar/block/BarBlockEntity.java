package com.texasbar.block;

import com.texasbar.registry.ModBlockEntities;
import net.minecraft.core.BlockPos;
import net.minecraft.core.NonNullList;
import net.minecraft.nbt.CompoundTag;
import net.minecraft.world.Container;
import net.minecraft.world.ContainerHelper;
import net.minecraft.world.ContainerListener;
import net.minecraft.world.SimpleContainer;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.level.block.entity.BlockEntity;
import net.minecraft.world.level.block.state.BlockState;

/**
 * The bar counter keeps the stock of the bar: drinks, snacks and ingredients for the staff.
 */
public class BarBlockEntity extends BlockEntity implements ContainerListener {
    public static final int STOCK_SIZE = 9;

    private final SimpleContainer stock = new SimpleContainer(STOCK_SIZE);

    public BarBlockEntity(BlockPos pos, BlockState state) {
        super(ModBlockEntities.BAR_COUNTER.get(), pos, state);
        this.stock.addListener(this);
    }

    public SimpleContainer getStock() {
        return this.stock;
    }

    @Override
    protected void saveAdditional(CompoundTag tag) {
        super.saveAdditional(tag);
        ContainerHelper.saveAllItems(tag, copyOfStock());
    }

    @Override
    public void load(CompoundTag tag) {
        super.load(tag);
        NonNullList<ItemStack> items = NonNullList.withSize(STOCK_SIZE, ItemStack.EMPTY);
        ContainerHelper.loadAllItems(tag, items);
        for (int i = 0; i < STOCK_SIZE; i++) {
            this.stock.setItem(i, items.get(i));
        }
    }

    @Override
    public void containerChanged(Container container) {
        this.setChanged();
    }

    private NonNullList<ItemStack> copyOfStock() {
        NonNullList<ItemStack> items = NonNullList.withSize(STOCK_SIZE, ItemStack.EMPTY);
        for (int i = 0; i < STOCK_SIZE; i++) {
            items.set(i, this.stock.getItem(i));
        }
        return items;
    }
}
