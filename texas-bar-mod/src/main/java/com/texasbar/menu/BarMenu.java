package com.texasbar.menu;

import com.texasbar.bar.BarManager;
import com.texasbar.block.BarBlockEntity;
import com.texasbar.data.BarData;
import com.texasbar.data.StaffType;
import com.texasbar.data.UpgradeType;
import com.texasbar.registry.ModItems;
import com.texasbar.registry.ModMenus;
import net.minecraft.ChatFormatting;
import net.minecraft.core.BlockPos;
import net.minecraft.network.FriendlyByteBuf;
import net.minecraft.network.chat.Component;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.sounds.SoundEvents;
import net.minecraft.sounds.SoundSource;
import net.minecraft.world.Container;
import net.minecraft.world.SimpleContainer;
import net.minecraft.world.entity.player.Inventory;
import net.minecraft.world.entity.player.Player;
import net.minecraft.world.inventory.AbstractContainerMenu;
import net.minecraft.world.inventory.ContainerData;
import net.minecraft.world.inventory.SimpleContainerData;
import net.minecraft.world.inventory.Slot;
import net.minecraft.world.item.ItemStack;

import javax.annotation.Nullable;

/**
 * The management menu of a bar: the stock (9 slots) plus buttons for hiring staff, buying upgrades
 * and withdrawing money from the cash register.
 *
 * <p>Purchases are paid from the cash register first and then from the dollars in the player's inventory.</p>
 */
public class BarMenu extends AbstractContainerMenu {
    public static final int STOCK_SIZE = BarBlockEntity.STOCK_SIZE;
    public static final int STAFF_BUTTONS = StaffType.values().length;
    public static final int UPGRADE_BUTTONS = UpgradeType.values().length;
    public static final int ACTION_BUTTONS = STAFF_BUTTONS + UPGRADE_BUTTONS;
    public static final int BTN_WITHDRAW = ACTION_BUTTONS;
    public static final int BTN_TOGGLE_OPEN = ACTION_BUTTONS + 1;

    // Positions of the slots inside the 176x240 window; the screen draws the cells at these coordinates.
    public static final int STOCK_Y = 28;
    public static final int INVENTORY_Y = 166;
    public static final int HOTBAR_Y = 220;

    // Indices of the values synchronised to the client.
    public static final int DATA_CASH = 0;
    public static final int DATA_REPUTATION = 1;
    public static final int DATA_PARTY = 2;
    public static final int DATA_UPGRADE_BASE = 3;
    public static final int DATA_STAFF_BASE = DATA_UPGRADE_BASE + UPGRADE_BUTTONS;
    public static final int DATA_OPEN = DATA_STAFF_BASE + STAFF_BUTTONS;
    public static final int DATA_CAPACITY = DATA_OPEN + 1;
    public static final int DATA_SERVED = DATA_OPEN + 2;
    public static final int DATA_COUNT = DATA_OPEN + 3;

    private final ContainerData data;
    private final BlockPos pos;
    @Nullable
    private final BarBlockEntity blockEntity;
    @Nullable
    private final BarData bar;

    /** Client-side constructor (the stock and the numbers are filled in by the server). */
    public BarMenu(int id, Inventory inventory, FriendlyByteBuf buf) {
        this(id, inventory, new SimpleContainer(STOCK_SIZE), new SimpleContainerData(DATA_COUNT),
                buf.readBlockPos(), null, null);
    }

    /** Server-side constructor. */
    public BarMenu(int id, Inventory inventory, BarBlockEntity blockEntity, BarData bar) {
        this(id, inventory, blockEntity.getStock(), new BarContainerData(bar), blockEntity.getBlockPos(),
                blockEntity, bar);
    }

    private BarMenu(int id, Inventory inventory, Container stock, ContainerData data, BlockPos pos,
                    @Nullable BarBlockEntity blockEntity, @Nullable BarData bar) {
        super(ModMenus.BAR_MENU.get(), id);
        this.data = data;
        this.pos = pos;
        this.blockEntity = blockEntity;
        this.bar = bar;

        for (int i = 0; i < STOCK_SIZE; i++) {
            this.addSlot(new Slot(stock, i, 8 + i * 18, STOCK_Y));
        }
        for (int row = 0; row < 3; row++) {
            for (int col = 0; col < 9; col++) {
                this.addSlot(new Slot(inventory, col + row * 9 + 9, 8 + col * 18, INVENTORY_Y + row * 18));
            }
        }
        for (int col = 0; col < 9; col++) {
            this.addSlot(new Slot(inventory, col, 8 + col * 18, HOTBAR_Y));
        }
        this.addDataSlots(data);
    }

    public int getData(int index) {
        return this.data.get(index);
    }

    public BlockPos getPos() {
        return this.pos;
    }

    @Override
    public ItemStack quickMoveStack(Player player, int index) {
        ItemStack result = ItemStack.EMPTY;
        Slot slot = this.slots.get(index);
        if (slot != null && slot.hasItem()) {
            ItemStack stack = slot.getItem();
            result = stack.copy();
            if (index < STOCK_SIZE) {
                if (!this.moveItemStackTo(stack, STOCK_SIZE, this.slots.size(), true)) {
                    return ItemStack.EMPTY;
                }
            } else if (!this.moveItemStackTo(stack, 0, STOCK_SIZE, false)) {
                return ItemStack.EMPTY;
            }
            if (stack.isEmpty()) {
                slot.set(ItemStack.EMPTY);
            } else {
                slot.setChanged();
            }
        }
        return result;
    }

    @Override
    public boolean stillValid(Player player) {
        return this.blockEntity == null || Container.stillValidBlockEntity(this.blockEntity, player);
    }

    @Override
    public boolean clickMenuButton(Player player, int id) {
        if (this.bar == null || this.blockEntity == null || !(player instanceof ServerPlayer serverPlayer)
                || !(this.blockEntity.getLevel() instanceof ServerLevel level)) {
            return false;
        }
        BarData bar = this.bar;
        if (id >= 0 && id < STAFF_BUTTONS) {
            hireStaff(serverPlayer, level, bar, StaffType.values()[id]);
            return true;
        }
        if (id >= STAFF_BUTTONS && id < ACTION_BUTTONS) {
            buyUpgrade(serverPlayer, level, bar, UpgradeType.values()[id - STAFF_BUTTONS]);
            return true;
        }
        if (id == BTN_WITHDRAW) {
            withdraw(serverPlayer, level, bar);
            return true;
        }
        if (id == BTN_TOGGLE_OPEN) {
            bar.setOpen(!bar.isOpen());
            level.playSound(null, this.pos, SoundEvents.UI_BUTTON_CLICK.value(), SoundSource.BLOCKS, 0.8F, 1.0F);
            return true;
        }
        return false;
    }

    private void hireStaff(ServerPlayer player, ServerLevel level, BarData bar, StaffType type) {
        int hired = bar.getStaff(type);
        if (hired >= type.max()) {
            player.displayClientMessage(Component.translatable("message.texasbar.already_maxed")
                    .withStyle(ChatFormatting.RED), true);
            return;
        }
        int cost = type.nextCost(hired);
        if (!spend(player, bar, cost)) {
            player.displayClientMessage(Component.translatable("message.texasbar.not_enough_money", String.valueOf(cost))
                    .withStyle(ChatFormatting.RED), true);
            return;
        }
        bar.setStaff(type, hired + 1);
        BarManager.syncStaff(level, bar);
        level.playSound(null, this.pos, SoundEvents.PLAYER_LEVELUP, SoundSource.BLOCKS, 0.8F, 1.2F);
        player.displayClientMessage(Component.translatable("message.texasbar.hired", Component.translatable(type.translationKey()))
                .withStyle(ChatFormatting.GREEN), true);
    }

    private void buyUpgrade(ServerPlayer player, ServerLevel level, BarData bar, UpgradeType type) {
        int current = bar.getLevel(type);
        if (current >= type.maxLevel()) {
            player.displayClientMessage(Component.translatable("message.texasbar.already_maxed")
                    .withStyle(ChatFormatting.RED), true);
            return;
        }
        int cost = type.nextCost(current);
        if (!spend(player, bar, cost)) {
            player.displayClientMessage(Component.translatable("message.texasbar.not_enough_money", String.valueOf(cost))
                    .withStyle(ChatFormatting.RED), true);
            return;
        }
        bar.setLevel(type, current + 1);
        level.playSound(null, this.pos, SoundEvents.PLAYER_LEVELUP, SoundSource.BLOCKS, 0.8F, 1.4F);
        player.displayClientMessage(Component.translatable("message.texasbar.upgraded", Component.translatable(type.translationKey()))
                .withStyle(ChatFormatting.GREEN), true);
    }

    /** Pays from the cash register first and takes the rest from the dollars in the player's inventory. */
    private boolean spend(ServerPlayer player, BarData bar, int cost) {
        int inRegister = bar.getCash();
        if (inRegister >= cost) {
            bar.setCash(inRegister - cost);
            return true;
        }
        int fromPocket = cost - inRegister;
        if (countDollars(player) < fromPocket) {
            return false;
        }
        bar.setCash(0);
        removeDollars(player, fromPocket);
        return true;
    }

    private void withdraw(ServerPlayer player, ServerLevel level, BarData bar) {
        int cash = bar.getCash();
        if (cash <= 0) {
            player.displayClientMessage(Component.translatable("message.texasbar.nothing_to_withdraw")
                    .withStyle(ChatFormatting.GRAY), true);
            return;
        }
        int given = BarManager.giveDollars(player, cash);
        bar.setCash(cash - given);
        level.playSound(null, this.pos, SoundEvents.ITEM_PICKUP, SoundSource.PLAYERS, 0.8F, 1.0F);
        player.displayClientMessage(Component.translatable("message.texasbar.withdrawn", String.valueOf(given))
                .withStyle(ChatFormatting.GREEN), true);
    }

    private static int countDollars(ServerPlayer player) {
        Inventory inventory = player.getInventory();
        int count = 0;
        for (int i = 0; i < inventory.getContainerSize(); i++) {
            ItemStack stack = inventory.getItem(i);
            if (stack.is(ModItems.DOLLAR.get())) {
                count += stack.getCount();
            }
        }
        return count;
    }

    private static void removeDollars(ServerPlayer player, int amount) {
        Inventory inventory = player.getInventory();
        int remaining = amount;
        for (int i = 0; i < inventory.getContainerSize() && remaining > 0; i++) {
            ItemStack stack = inventory.getItem(i);
            if (!stack.is(ModItems.DOLLAR.get())) {
                continue;
            }
            int take = Math.min(remaining, stack.getCount());
            stack.shrink(take);
            remaining -= take;
            if (stack.isEmpty()) {
                inventory.setItem(i, ItemStack.EMPTY);
            }
        }
    }

    /** Reads the current numbers of the bar for the client. */
    private static class BarContainerData implements ContainerData {
        private final BarData bar;

        private BarContainerData(BarData bar) {
            this.bar = bar;
        }

        @Override
        public int get(int index) {
            if (index == DATA_CASH) {
                return this.bar.getCash();
            }
            if (index == DATA_REPUTATION) {
                return this.bar.getReputation();
            }
            if (index == DATA_PARTY) {
                return this.bar.getParty();
            }
            if (index >= DATA_UPGRADE_BASE && index < DATA_STAFF_BASE) {
                return this.bar.getLevel(UpgradeType.values()[index - DATA_UPGRADE_BASE]);
            }
            if (index >= DATA_STAFF_BASE && index < DATA_OPEN) {
                return this.bar.getStaff(StaffType.values()[index - DATA_STAFF_BASE]);
            }
            if (index == DATA_OPEN) {
                return this.bar.isOpen() ? 1 : 0;
            }
            if (index == DATA_CAPACITY) {
                return this.bar.getCapacity();
            }
            if (index == DATA_SERVED) {
                return this.bar.getServedTotal();
            }
            return 0;
        }

        @Override
        public void set(int index, int value) {
            // Only the open/closed switch may be changed by the client.
            if (index == DATA_OPEN) {
                this.bar.setOpen(value != 0);
            }
        }

        @Override
        public int getCount() {
            return DATA_COUNT;
        }
    }
}
