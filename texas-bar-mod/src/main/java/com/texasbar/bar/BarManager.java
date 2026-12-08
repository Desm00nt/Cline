package com.texasbar.bar;

import com.texasbar.Config;
import com.texasbar.block.BarBlockEntity;
import com.texasbar.block.BarCounterBlock;
import com.texasbar.data.BarData;
import com.texasbar.data.BarSavedData;
import com.texasbar.data.MenuProduct;
import com.texasbar.data.StaffType;
import com.texasbar.data.UpgradeType;
import com.texasbar.entity.BarNpc;
import com.texasbar.menu.BarMenu;
import com.texasbar.registry.ModEntities;
import com.texasbar.registry.ModItems;
import net.minecraft.ChatFormatting;
import net.minecraft.core.BlockPos;
import net.minecraft.core.Direction;
import net.minecraft.core.Holder;
import net.minecraft.core.particles.ParticleTypes;
import net.minecraft.network.chat.Component;
import net.minecraft.network.chat.MutableComponent;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.sounds.SoundEvent;
import net.minecraft.sounds.SoundEvents;
import net.minecraft.sounds.SoundSource;
import net.minecraft.util.RandomSource;
import net.minecraft.world.SimpleMenuProvider;
import net.minecraft.world.entity.player.Inventory;
import net.minecraft.world.entity.player.Player;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.phys.AABB;
import net.minecraft.world.phys.Vec3;
import net.minecraftforge.network.NetworkHooks;

import javax.annotation.Nullable;
import java.util.ArrayList;
import java.util.EnumMap;
import java.util.List;

/**
 * All the server-side logic of the bars: customers, staff, money and atmosphere.
 * Called once per second for every bar counter in the world.
 */
public final class BarManager {
    private static final double NOTIFY_RADIUS = 24.0D;
    /** The staff stops cooking a product when the bar already has this many of it. */
    private static final int STOCK_CAP = 16;

    private static final List<Holder.Reference<SoundEvent>> MUSIC_NOTES = List.of(
            SoundEvents.NOTE_BLOCK_BASS, SoundEvents.NOTE_BLOCK_HARP, SoundEvents.NOTE_BLOCK_PLING);

    private BarManager() {
    }

    // ------------------------------------------------------------------ ticking

    public static void tickLevel(ServerLevel level) {
        if (level.getGameTime() % 20L != 0L) {
            return;
        }
        BarSavedData saved = BarSavedData.get(level);
        for (BarData bar : saved.getBars()) {
            tickBar(level, saved, bar);
        }
    }

    private static void tickBar(ServerLevel level, BarSavedData saved, BarData bar) {
        BlockPos pos = bar.getPos();
        if (!level.isLoaded(pos)) {
            // The bar is in an unloaded chunk: leave it alone until the chunk is back.
            return;
        }
        BarBlockEntity blockEntity = getBlockEntity(level, pos);
        if (blockEntity == null) {
            removeBar(level, pos, false);
            return;
        }
        if (!bar.isOpen() || !Config.ENABLE_CUSTOMERS.get()) {
            return;
        }

        List<BarNpc> npcs = level.getEntitiesOfClass(BarNpc.class, new AABB(pos).inflate(NOTIFY_RADIUS),
                npc -> pos.equals(npc.getBarPos()));
        List<BarNpc> customers = new ArrayList<>();
        EnumMap<StaffType, Integer> staffPresent = new EnumMap<>(StaffType.class);
        for (StaffType type : StaffType.values()) {
            staffPresent.put(type, 0);
        }
        boolean rowdy = false;
        for (BarNpc npc : npcs) {
            if (npc.isCustomer()) {
                customers.add(npc);
                if (npc.isRowdy() && npc.isWaiting()) {
                    rowdy = true;
                }
            } else {
                StaffType type = staffTypeOf(npc);
                if (type != null) {
                    staffPresent.put(type, staffPresent.get(type) + 1);
                }
            }
        }
        bar.setRowdyPresent(rowdy);

        syncStaff(level, bar, staffPresent, npcs);

        if (customers.size() < bar.getCapacity() && bar.tickSpawnTimer()) {
            spawnCustomer(level, bar, customers);
        }

        tickProduction(level, bar, blockEntity);
        tickAutoServe(level, bar, blockEntity, customers);
        tickBouncers(level, bar, customers);
        tickAtmosphere(level, bar, customers);
        if (rowdy) {
            bar.addParty(-1);
        }
        saved.setDirty();
    }

    private static void tickProduction(ServerLevel level, BarData bar, BarBlockEntity blockEntity) {
        int bartenders = bar.getStaff(StaffType.BARTENDER);
        int cooks = bar.getStaff(StaffType.COOK);
        if (bartenders <= 0 && cooks <= 0) {
            return;
        }
        int interval = Math.max(2, 9 - 2 * Math.max(bartenders, cooks));
        bar.clampProductionTimer(interval);
        if (!bar.tickProductionTimer(interval)) {
            return;
        }
        if (bartenders > 0) {
            tryProduce(level, bar, blockEntity, true);
        }
        if (cooks > 0) {
            tryProduce(level, bar, blockEntity, false);
        }
    }

    /** The bartender or the cook prepares one product from the ingredients found in the stock. */
    private static void tryProduce(ServerLevel level, BarData bar, BarBlockEntity blockEntity, boolean drinks) {
        List<MenuProduct> candidates = new ArrayList<>();
        for (MenuProduct product : MenuProduct.values()) {
            if (product.isDrink() == drinks
                    && product.requiredMenuLevel() <= bar.getLevel(UpgradeType.MENU)
                    && blockEntity.getStock().countItem(product.item()) < STOCK_CAP) {
                candidates.add(product);
            }
        }
        if (candidates.isEmpty()) {
            return;
        }
        // Start at a random product and try the others until one of them can be prepared.
        int start = level.getRandom().nextInt(candidates.size());
        for (int i = 0; i < candidates.size(); i++) {
            MenuProduct product = candidates.get((start + i) % candidates.size());
            if (!product.craft(blockEntity.getStock())) {
                continue;
            }
            BlockPos pos = bar.getPos();
            level.sendParticles(drinks ? ParticleTypes.CLOUD : ParticleTypes.SMOKE,
                    pos.getX() + 0.5D, pos.getY() + 1.2D, pos.getZ() + 0.5D, 6, 0.3D, 0.2D, 0.3D, 0.02D);
            level.playSound(null, pos, drinks ? SoundEvents.NOTE_BLOCK_PLING.value() : SoundEvents.NOTE_BLOCK_BASS.value(),
                    SoundSource.BLOCKS, 0.7F, drinks ? 0.8F : 1.5F);
            return;
        }
    }

    private static void tickAutoServe(ServerLevel level, BarData bar, BarBlockEntity blockEntity,
                                      List<BarNpc> customers) {
        if (bar.getServeCooldown() > 0) {
            bar.decServeCooldown();
            return;
        }
        int bartenders = bar.getStaff(StaffType.BARTENDER);
        int cooks = bar.getStaff(StaffType.COOK);
        int waiters = bar.getStaff(StaffType.WAITER);
        for (BarNpc npc : customers) {
            if (!npc.isWaiting() || npc.isRowdy()) {
                continue;
            }
            MenuProduct product = npc.getOrder();
            if (product == null) {
                continue;
            }
            boolean canServe = waiters > 0 || (product.isDrink() ? bartenders > 0 : cooks > 0);
            if (!canServe || !MenuProduct.removeOne(blockEntity.getStock(), product.item())) {
                continue;
            }
            serveCustomer(level, bar, npc, product);
            bar.setServeCooldown(Math.max(1, 5 - waiters - bar.getLevel(UpgradeType.INTERIOR) / 2));
            return;
        }
    }

    private static void tickBouncers(ServerLevel level, BarData bar, List<BarNpc> customers) {
        int bouncers = bar.getStaff(StaffType.BOUNCER);
        if (bouncers <= 0) {
            return;
        }
        int reaction = Math.max(2, 6 - bouncers) * 20;
        for (BarNpc npc : customers) {
            if (npc.isRowdy() && npc.isWaiting() && npc.getWaitTimer() <= BarNpc.ROWDY_TIME - reaction) {
                throwOutRowdy(level, bar, npc, null);
                return;
            }
        }
    }

    private static void tickAtmosphere(ServerLevel level, BarData bar, List<BarNpc> customers) {
        boolean partying = false;
        for (BarNpc npc : customers) {
            if (npc.getState() == BarNpc.State.PARTYING) {
                partying = true;
                break;
            }
        }
        int music = bar.getLevel(UpgradeType.MUSIC);
        if (bar.tickDecayTimer() && !partying) {
            bar.addParty(music > 0 ? music - 1 : -1);
        }
        if (music > 0 && !customers.isEmpty() && bar.tickMusicTimer()) {
            BlockPos pos = bar.getPos();
            Holder.Reference<SoundEvent> note = MUSIC_NOTES.get(level.getRandom().nextInt(MUSIC_NOTES.size()));
            level.playSound(null, pos, note.value(), SoundSource.RECORDS, 0.6F, 0.8F + level.getRandom().nextFloat() * 0.6F);
            level.sendParticles(ParticleTypes.NOTE, pos.getX() + 0.5D, pos.getY() + 1.5D, pos.getZ() + 0.5D,
                    2, 0.4D, 0.2D, 0.4D, 0.0D);
        }
    }

    // ------------------------------------------------------------------ customers

    private static void spawnCustomer(ServerLevel level, BarData bar, List<BarNpc> customers) {
        BlockPos pos = bar.getPos();
        Direction facing = facingOf(level, pos);
        RandomSource random = level.getRandom();
        for (int attempt = 0; attempt < 10; attempt++) {
            double angle = random.nextDouble() * Math.PI * 2.0D;
            double distance = 8.0D + random.nextDouble() * 5.0D;
            BlockPos around = BlockPos.containing(pos.getX() + 0.5D + Math.cos(angle) * distance, pos.getY(),
                    pos.getZ() + 0.5D + Math.sin(angle) * distance);
            BlockPos spawn = findStandable(level, around);
            if (spawn == null) {
                continue;
            }
            boolean rowdy = !bar.isRowdyPresent()
                    && random.nextDouble() < Config.ROWDY_CHANCE.get() * Math.max(0.0D, 1.0D - 0.3D * bar.getStaff(StaffType.BOUNCER));
            int patience = (40 + 10 * bar.getStaff(StaffType.WAITER)) * 20;
            BarNpc npc = new BarNpc(ModEntities.BAR_NPC.get(), level);
            npc.moveTo(spawn.getX() + 0.5D, spawn.getY(), spawn.getZ() + 0.5D, random.nextFloat() * 360.0F, 0.0F);
            npc.initCustomer(pos, serviceSpot(level, bar, facing, customers), rowdy, patience,
                    random.nextInt(BarNpc.NAME_COUNT));
            if (level.addFreshEntity(npc)) {
                return;
            }
        }
    }

    /**
     * A free spot in front of the counter where the customer waits for his order. The spots form a
     * 4x3 grid, and the one farthest from the other customers is taken, so that guests (and the text
     * above their heads) do not end up on top of each other.
     */
    private static Vec3 serviceSpot(ServerLevel level, BarData bar, Direction facing, List<BarNpc> customers) {
        BlockPos pos = bar.getPos();
        RandomSource random = level.getRandom();
        Direction side = facing.getClockWise();
        Vec3 best = null;
        double bestScore = -1.0D;
        for (int row = 0; row < 3; row++) {
            for (int column = 0; column < 4; column++) {
                double forward = 1.4D + row * 1.1D;
                double lateral = (column - 1.5D) * 1.2D;
                double x = pos.getX() + 0.5D + facing.getStepX() * forward + side.getStepX() * lateral;
                double z = pos.getZ() + 0.5D + facing.getStepZ() * forward + side.getStepZ() * lateral;
                BlockPos standable = findStandable(level, BlockPos.containing(x, pos.getY(), z));
                if (standable == null) {
                    continue;
                }
                Vec3 candidate = new Vec3(standable.getX() + 0.5D, standable.getY(), standable.getZ() + 0.5D);
                double nearest = 4.0D;
                for (BarNpc npc : customers) {
                    nearest = Math.min(nearest, candidate.distanceTo(npc.getDestination()));
                }
                double score = nearest + random.nextDouble() * 0.5D;
                if (score > bestScore) {
                    bestScore = score;
                    best = candidate;
                }
            }
        }
        if (best != null) {
            return best;
        }
        // Nothing standable in front of the counter: aim at a random position there.
        double forward = 1.3D + random.nextDouble() * 0.9D;
        double lateral = (random.nextDouble() - 0.5D) * 2.6D;
        double x = pos.getX() + 0.5D + facing.getStepX() * forward + side.getStepX() * lateral;
        double z = pos.getZ() + 0.5D + facing.getStepZ() * forward + side.getStepZ() * lateral;
        return new Vec3(x, pos.getY(), z);
    }

    public static void announceOrder(ServerLevel level, BarNpc npc, MenuProduct product) {
        level.sendParticles(ParticleTypes.NOTE, npc.getX(), npc.getY() + 2.2D, npc.getZ(), 2, 0.2D, 0.1D, 0.2D, 0.0D);
        level.playSound(null, npc.blockPosition(), SoundEvents.NOTE_BLOCK_PLING.value(), SoundSource.NEUTRAL, 0.8F, 1.2F);
        notifyPlayers(level, npc.blockPosition(),
                Component.translatable("message.texasbar.new_order", npc.getNameComponent(), product.displayName()), false);
    }

    /** Called after the ordered product has been taken from the stock or from the player's hand. */
    public static void serveCustomer(ServerLevel level, BarData bar, BarNpc npc, MenuProduct product) {
        double tipRate = (0.05D + 0.06D * bar.getLevel(UpgradeType.INTERIOR) + 0.05D * bar.getStaff(StaffType.WAITER))
                * (0.5D + bar.getParty() / 100.0D);
        int tip = (int) Math.round(product.price() * tipRate * (0.5D + level.getRandom().nextDouble()));
        int total = product.price() + tip;
        bar.addCash(total);
        bar.addReputation(1);
        bar.addParty(2 + bar.getLevel(UpgradeType.MUSIC));
        bar.incServed();
        npc.onServed(level);
        level.sendParticles(ParticleTypes.HEART, npc.getX(), npc.getY() + 2.0D, npc.getZ(), 4, 0.3D, 0.2D, 0.3D, 0.02D);
        level.playSound(null, npc.blockPosition(), SoundEvents.VILLAGER_YES, SoundSource.NEUTRAL, 1.0F, 1.0F);
        level.playSound(null, npc.blockPosition(), SoundEvents.EXPERIENCE_ORB_PICKUP, SoundSource.PLAYERS, 0.7F, 1.0F);
        notifyPlayers(level, npc.blockPosition(),
                Component.translatable("message.texasbar.served", product.displayName(), String.valueOf(total), String.valueOf(tip))
                        .withStyle(ChatFormatting.GREEN), true);
    }

    public static void onCustomerLost(ServerLevel level, BarData bar, BarNpc npc) {
        bar.addReputation(-3);
        bar.addParty(-5);
        bar.incLost();
        npc.startLeaving();
        level.sendParticles(ParticleTypes.ANGRY_VILLAGER, npc.getX(), npc.getY() + 2.1D, npc.getZ(), 3, 0.3D, 0.2D, 0.3D, 0.0D);
        level.playSound(null, npc.blockPosition(), SoundEvents.VILLAGER_NO, SoundSource.NEUTRAL, 1.0F, 0.8F);
        notifyPlayers(level, npc.blockPosition(),
                Component.translatable("message.texasbar.customer_lost").withStyle(ChatFormatting.RED), true);
    }

    public static void onRowdyLeft(ServerLevel level, BarData bar, BarNpc npc) {
        bar.addReputation(-4);
        bar.addParty(-4);
        npc.startLeaving();
        notifyPlayers(level, npc.blockPosition(),
                Component.translatable("message.texasbar.rowdy_left").withStyle(ChatFormatting.RED), true);
    }

    public static void throwOutRowdy(ServerLevel level, BarData bar, BarNpc npc, @Nullable Player byPlayer) {
        bar.addReputation(2);
        bar.addParty(4);
        BlockPos pos = npc.blockPosition();
        npc.throwOut(level);
        level.playSound(null, pos, SoundEvents.VILLAGER_HURT, SoundSource.NEUTRAL, 1.0F, 0.7F);
        MutableComponent message = (byPlayer == null
                ? Component.translatable("message.texasbar.rowdy_thrown_bouncer")
                : Component.translatable("message.texasbar.rowdy_thrown", byPlayer.getDisplayName()))
                .withStyle(ChatFormatting.GOLD);
        notifyPlayers(level, pos, message, true);
    }

    // ------------------------------------------------------------------ staff

    /** Makes the number of staff NPCs around the bar match the hired staff. */
    public static void syncStaff(ServerLevel level, BarData bar) {
        BlockPos pos = bar.getPos();
        List<BarNpc> npcs = level.getEntitiesOfClass(BarNpc.class, new AABB(pos).inflate(NOTIFY_RADIUS),
                npc -> pos.equals(npc.getBarPos()));
        EnumMap<StaffType, Integer> present = new EnumMap<>(StaffType.class);
        for (StaffType type : StaffType.values()) {
            present.put(type, 0);
        }
        for (BarNpc npc : npcs) {
            StaffType type = staffTypeOf(npc);
            if (type != null) {
                present.put(type, present.get(type) + 1);
            }
        }
        syncStaff(level, bar, present, npcs);
    }

    private static void syncStaff(ServerLevel level, BarData bar, EnumMap<StaffType, Integer> present, List<BarNpc> npcs) {
        for (StaffType type : StaffType.values()) {
            int wanted = bar.getStaff(type);
            int have = present.getOrDefault(type, 0);
            if (have < wanted) {
                for (int i = have; i < wanted; i++) {
                    spawnStaff(level, bar, type, i);
                }
            } else if (have > wanted) {
                int remove = have - wanted;
                for (BarNpc npc : npcs) {
                    if (remove <= 0) {
                        break;
                    }
                    if (staffTypeOf(npc) == type) {
                        npc.discard();
                        remove--;
                    }
                }
            }
        }
    }

    private static void spawnStaff(ServerLevel level, BarData bar, StaffType type, int index) {
        Direction facing = facingOf(level, bar.getPos());
        BlockPos spot = staffSpot(level, bar, facing, type.ordinal() + index * 4);
        BarNpc npc = new BarNpc(ModEntities.BAR_NPC.get(), level);
        npc.moveTo(spot.getX() + 0.5D, spot.getY(), spot.getZ() + 0.5D, facing.toYRot(), 0.0F);
        npc.initStaff(type, bar.getPos(), level.getRandom().nextInt(BarNpc.NAME_COUNT));
        level.addFreshEntity(npc);
    }

    /** Staff stand in a grid behind the counter: one column per staff type, one row per hire. */
    private static BlockPos staffSpot(ServerLevel level, BarData bar, Direction facing, int slot) {
        Direction back = facing.getOpposite();
        Direction side = facing.getClockWise();
        double lateral = (slot % 4 - 1.5D) * 1.15D;
        double depth = 1.0D + slot / 4 * 1.1D;
        double x = bar.getPos().getX() + 0.5D + back.getStepX() * depth + side.getStepX() * lateral;
        double z = bar.getPos().getZ() + 0.5D + back.getStepZ() * depth + side.getStepZ() * lateral;
        BlockPos standable = findStandable(level, BlockPos.containing(x, bar.getPos().getY(), z));
        return standable != null ? standable : bar.getPos().above();
    }

    @Nullable
    private static StaffType staffTypeOf(BarNpc npc) {
        if (npc.isCustomer()) {
            return null;
        }
        try {
            return StaffType.valueOf(npc.getRole().name());
        } catch (IllegalArgumentException exception) {
            return null;
        }
    }

    // ------------------------------------------------------------------ helpers

    @Nullable
    public static BarBlockEntity getBlockEntity(ServerLevel level, BlockPos pos) {
        return level.getBlockEntity(pos) instanceof BarBlockEntity blockEntity ? blockEntity : null;
    }

    private static Direction facingOf(ServerLevel level, BlockPos pos) {
        BlockState state = level.getBlockState(pos);
        return state.getBlock() instanceof BarCounterBlock ? state.getValue(BarCounterBlock.FACING) : Direction.NORTH;
    }

    /** Finds the closest block a villager can stand on near the given position. */
    @Nullable
    public static BlockPos findStandable(ServerLevel level, BlockPos around) {
        BlockPos best = null;
        double bestDistance = Double.MAX_VALUE;
        for (int dy = 2; dy >= -3; dy--) {
            for (int dx = -2; dx <= 2; dx++) {
                for (int dz = -2; dz <= 2; dz++) {
                    BlockPos pos = around.offset(dx, dy, dz);
                    if (!level.isLoaded(pos) || !isStandable(level, pos)) {
                        continue;
                    }
                    double distance = dx * dx + dz * dz + dy * dy * 1.5D;
                    if (distance < bestDistance) {
                        bestDistance = distance;
                        best = pos;
                    }
                }
            }
        }
        return best;
    }

    private static boolean isStandable(ServerLevel level, BlockPos pos) {
        BlockPos below = pos.below();
        return level.getBlockState(below).isFaceSturdy(level, below, Direction.UP)
                && level.getBlockState(pos).isAir()
                && level.getBlockState(pos.above()).isAir();
    }

    public static void notifyPlayers(ServerLevel level, BlockPos pos, Component message, boolean actionBar) {
        for (ServerPlayer player : level.players()) {
            if (player.distanceToSqr(pos.getX() + 0.5D, pos.getY() + 0.5D, pos.getZ() + 0.5D) < NOTIFY_RADIUS * NOTIFY_RADIUS) {
                player.displayClientMessage(message, actionBar);
            }
        }
    }

    /** Closes the bar at the given counter and removes everybody who worked or partied there. */
    public static void removeBar(ServerLevel level, BlockPos pos, boolean announce) {
        BarSavedData saved = BarSavedData.get(level);
        if (saved.getBar(pos) == null) {
            return;
        }
        saved.removeBar(pos);
        for (BarNpc npc : level.getEntitiesOfClass(BarNpc.class, new AABB(pos).inflate(32.0D),
                npc -> pos.equals(npc.getBarPos()))) {
            npc.discard();
        }
        if (announce) {
            notifyPlayers(level, pos, Component.translatable("message.texasbar.bar_closed").withStyle(ChatFormatting.GRAY), false);
        }
    }

    public static void openMenu(ServerLevel level, ServerPlayer player, BlockPos pos) {
        BarBlockEntity blockEntity = getBlockEntity(level, pos);
        if (blockEntity == null) {
            player.displayClientMessage(Component.translatable("message.texasbar.no_bar").withStyle(ChatFormatting.RED), true);
            return;
        }
        BarData bar = BarSavedData.get(level).getOrCreateBar(pos);
        NetworkHooks.openScreen(player,
                new SimpleMenuProvider((id, inventory, p) -> new BarMenu(id, inventory, blockEntity, bar),
                        Component.translatable("menu.texasbar.bar")),
                pos);
    }

    /** Puts dollars into the player's inventory (overflow is dropped). Returns the amount actually given. */
    public static int giveDollars(ServerPlayer player, int amount) {
        Inventory inventory = player.getInventory();
        int remaining = amount;
        for (int i = 0; i < inventory.getContainerSize() && remaining > 0; i++) {
            ItemStack existing = inventory.getItem(i);
            if (!existing.isEmpty() && existing.is(ModItems.DOLLAR.get()) && existing.getCount() < 64) {
                int add = Math.min(remaining, 64 - existing.getCount());
                existing.grow(add);
                remaining -= add;
            }
        }
        for (int i = 0; i < inventory.getContainerSize() && remaining > 0; i++) {
            if (inventory.getItem(i).isEmpty()) {
                int add = Math.min(remaining, 64);
                inventory.setItem(i, new ItemStack(ModItems.DOLLAR.get(), add));
                remaining -= add;
            }
        }
        if (remaining > 0) {
            player.drop(new ItemStack(ModItems.DOLLAR.get(), remaining), false);
        }
        return amount - remaining;
    }
}
