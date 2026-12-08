package com.texasbar.entity;

import com.texasbar.bar.BarManager;
import com.texasbar.block.BarBlockEntity;
import com.texasbar.data.BarData;
import com.texasbar.data.BarSavedData;
import com.texasbar.data.MenuProduct;
import com.texasbar.data.StaffType;
import com.texasbar.data.UpgradeType;
import net.minecraft.ChatFormatting;
import net.minecraft.core.BlockPos;
import net.minecraft.core.particles.ParticleTypes;
import net.minecraft.nbt.CompoundTag;
import net.minecraft.network.chat.Component;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.world.InteractionHand;
import net.minecraft.world.InteractionResult;
import net.minecraft.world.damagesource.DamageSource;
import net.minecraft.world.entity.EntityType;
import net.minecraft.world.entity.ai.attributes.AttributeSupplier;
import net.minecraft.world.entity.ai.attributes.Attributes;
import net.minecraft.world.entity.ai.goal.FloatGoal;
import net.minecraft.world.entity.ai.goal.LookAtPlayerGoal;
import net.minecraft.world.entity.ai.goal.OpenDoorGoal;
import net.minecraft.world.entity.npc.Villager;
import net.minecraft.world.entity.npc.VillagerProfession;
import net.minecraft.world.entity.player.Player;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.level.Level;
import net.minecraft.world.phys.Vec3;

import javax.annotation.Nullable;

/**
 * A villager that works for, or visits, a bar.
 *
 * <p>Customers walk to the counter, order a product, wait to be served, party for a while and leave.
 * Staff members simply stand behind the counter; the bar logic decides when they serve or cook.</p>
 */
public class BarNpc extends Villager {
    public static final int NAME_COUNT = 16;
    /** How long a rowdy stays in the bar before leaving on his own (ticks). */
    public static final int ROWDY_TIME = 30 * 20;

    private static final VillagerProfession[] CUSTOMER_PROFESSIONS = {
            VillagerProfession.FARMER, VillagerProfession.LIBRARIAN, VillagerProfession.CLERIC,
            VillagerProfession.BUTCHER, VillagerProfession.MASON, VillagerProfession.SHEPHERD,
            VillagerProfession.FISHERMAN, VillagerProfession.CARTOGRAPHER, VillagerProfession.FLETCHER,
            VillagerProfession.LEATHERWORKER, VillagerProfession.TOOLSMITH, VillagerProfession.ARMORER,
            VillagerProfession.NITWIT, VillagerProfession.WEAPONSMITH
    };

    public enum Role {
        CUSTOMER("customer"),
        BARTENDER("bartender"),
        COOK("cook"),
        WAITER("waiter"),
        BOUNCER("bouncer");

        private final String id;

        Role(String id) {
            this.id = id;
        }

        public String id() {
            return this.id;
        }

        public static Role byName(String name) {
            for (Role role : values()) {
                if (role.id.equals(name)) {
                    return role;
                }
            }
            return CUSTOMER;
        }
    }

    public enum State {
        ARRIVING,
        WAITING,
        PARTYING,
        LEAVING
    }

    private Role role = Role.CUSTOMER;
    private State state = State.ARRIVING;
    private BlockPos barPos = BlockPos.ZERO;
    private String orderId = "";
    private boolean rowdy;
    private int timer;
    private int waitTimer;
    private int patience = 40 * 20;
    private double targetX;
    private double targetY;
    private double targetZ;
    private int navTimer;
    private int stuckTimer;
    private double lastX;
    private double lastZ;
    private int ordersDone;
    private int nameIndex;

    public BarNpc(EntityType<BarNpc> entityType, Level level) {
        super(entityType, level);
        this.goalSelector.addGoal(0, new FloatGoal(this));
        this.goalSelector.addGoal(1, new OpenDoorGoal(this, true));
        this.goalSelector.addGoal(2, new LookAtPlayerGoal(this, Player.class, 8.0F));
        this.setPersistenceRequired();
    }

    public static AttributeSupplier.Builder createAttributes() {
        return Villager.createAttributes().add(Attributes.MAX_HEALTH, 20.0D);
    }

    // ------------------------------------------------------------------ setup

    public void initCustomer(BlockPos barPos, Vec3 target, boolean rowdy, int patience, int nameIndex) {
        this.role = Role.CUSTOMER;
        this.barPos = barPos.immutable();
        this.state = State.ARRIVING;
        this.rowdy = rowdy;
        this.patience = patience;
        this.targetX = target.x;
        this.targetY = target.y;
        this.targetZ = target.z;
        this.nameIndex = nameIndex;
        this.lastX = this.getX();
        this.lastZ = this.getZ();
        VillagerProfession profession = rowdy
                ? VillagerProfession.WEAPONSMITH
                : CUSTOMER_PROFESSIONS[this.level().getRandom().nextInt(CUSTOMER_PROFESSIONS.length)];
        this.setVillagerData(this.getVillagerData().setProfession(profession));
        this.updateNameTag();
    }

    public void initStaff(StaffType type, BlockPos barPos, int nameIndex) {
        this.role = Role.valueOf(type.name());
        this.barPos = barPos.immutable();
        this.nameIndex = nameIndex;
        this.setVillagerData(this.getVillagerData().setProfession(type.profession()));
        this.updateNameTag();
    }

    // ------------------------------------------------------------------ accessors

    public Role getRole() {
        return this.role;
    }

    public boolean isCustomer() {
        return this.role == Role.CUSTOMER;
    }

    public State getState() {
        return this.state;
    }

    public boolean isWaiting() {
        return this.state == State.WAITING;
    }

    public boolean isRowdy() {
        return this.rowdy;
    }

    public BlockPos getBarPos() {
        return this.barPos;
    }

    public int getWaitTimer() {
        return this.waitTimer;
    }

    @Nullable
    public MenuProduct getOrder() {
        return MenuProduct.byName(this.orderId);
    }

    public Component getNameComponent() {
        return Component.translatable("name.texasbar." + this.nameIndex);
    }

    /** Where this NPC is heading: the spot in front of the counter, or the way out. */
    public Vec3 getDestination() {
        return new Vec3(this.targetX, this.targetY, this.targetZ);
    }

    // ------------------------------------------------------------------ AI

    @Override
    protected void customServerAiStep() {
        // The vanilla villager brain is disabled on purpose: bar NPCs are driven by the state machine below.
    }

    @Override
    public void tick() {
        super.tick();
        if (this.level().isClientSide || !(this.level() instanceof ServerLevel serverLevel)) {
            return;
        }
        if (this.role == Role.CUSTOMER) {
            this.tickCustomer(serverLevel);
        }
    }

    private void tickCustomer(ServerLevel level) {
        BarData bar = BarSavedData.get(level).getBar(this.barPos);
        if ((bar == null || !bar.isOpen()) && this.state != State.LEAVING) {
            this.startLeaving();
        }
        switch (this.state) {
            case ARRIVING -> this.tickArriving(level, bar);
            case WAITING -> this.tickWaiting(level, bar);
            case PARTYING -> this.tickPartying(level, bar);
            case LEAVING -> this.tickLeaving(level);
        }
    }

    private void tickArriving(ServerLevel level, @Nullable BarData bar) {
        if (bar == null) {
            return;
        }
        if (--this.navTimer <= 0) {
            this.navTimer = 20;
            this.getNavigation().moveTo(this.targetX, this.targetY, this.targetZ, 1.0D);
        }
        double dx = this.getX() - this.targetX;
        double dz = this.getZ() - this.targetZ;
        if (dx * dx + dz * dz < 1.7D) {
            this.placeOrder(level, bar);
            return;
        }
        if (this.tickCount % 40 == 0) {
            double moved = Math.abs(this.getX() - this.lastX) + Math.abs(this.getZ() - this.lastZ);
            this.lastX = this.getX();
            this.lastZ = this.getZ();
            if (moved < 0.35D) {
                this.stuckTimer += 40;
            } else {
                this.stuckTimer = 0;
            }
            if (this.stuckTimer >= 160) {
                // The customer cannot reach the bar (closed room, blocked door, ...): bring him over.
                this.stuckTimer = 0;
                this.teleportTo(this.targetX, this.targetY, this.targetZ);
                level.sendParticles(ParticleTypes.POOF, this.getX(), this.getY() + 0.9D, this.getZ(),
                        8, 0.3D, 0.3D, 0.3D, 0.02D);
            }
        }
    }

    private void placeOrder(ServerLevel level, BarData bar) {
        this.getNavigation().stop();
        this.state = State.WAITING;
        this.waitTimer = this.rowdy ? ROWDY_TIME : this.patience;
        this.orderId = "";
        if (!this.rowdy) {
            MenuProduct product = MenuProduct.pickRandom(level.getRandom(), bar.getLevel(UpgradeType.MENU));
            if (product != null) {
                this.orderId = product.name();
                BarManager.announceOrder(level, this, product);
            }
        }
        this.updateNameTag();
    }

    private void tickWaiting(ServerLevel level, @Nullable BarData bar) {
        this.getLookControl().setLookAt(this.barPos.getX() + 0.5D, this.barPos.getY() + 1.0D,
                this.barPos.getZ() + 0.5D, 10.0F, 10.0F);
        if (bar == null) {
            return;
        }
        if (this.rowdy) {
            if (this.tickCount % 30 == 0) {
                level.sendParticles(ParticleTypes.ANGRY_VILLAGER, this.getX(), this.getY() + 2.1D, this.getZ(),
                        1, 0.3D, 0.2D, 0.3D, 0.0D);
            }
            if (--this.waitTimer <= 0) {
                BarManager.onRowdyLeft(level, bar, this);
            }
            return;
        }
        // A rowdy guest makes everybody lose their patience twice as fast.
        this.waitTimer -= bar.isRowdyPresent() ? 2 : 1;
        if (this.waitTimer <= 0) {
            BarManager.onCustomerLost(level, bar, this);
        }
    }

    private void tickPartying(ServerLevel level, @Nullable BarData bar) {
        if (this.tickCount % 12 == 0) {
            level.sendParticles(ParticleTypes.NOTE, this.getX(), this.getY() + 2.1D, this.getZ(),
                    1, 0.3D, 0.2D, 0.3D, 0.0D);
        }
        if (this.onGround() && this.tickCount % 26 == 0) {
            this.setDeltaMovement(this.getDeltaMovement().add(0.0D, 0.36D, 0.0D));
            this.hasImpulse = true;
        }
        if (--this.timer > 0) {
            return;
        }
        boolean again = bar != null && this.ordersDone < 3
                && level.getRandom().nextDouble() < 0.2D + 0.15D * bar.getLevel(UpgradeType.MUSIC) + bar.getParty() / 400.0D;
        if (again) {
            this.placeOrder(level, bar);
        } else {
            this.startLeaving();
        }
    }

    private void tickLeaving(ServerLevel level) {
        if (--this.navTimer <= 0) {
            this.navTimer = 20;
            this.getNavigation().moveTo(this.targetX, this.targetY, this.targetZ, 1.0D);
        }
        if (--this.timer <= 0) {
            this.despawn(level);
        }
    }

    public void startLeaving() {
        this.state = State.LEAVING;
        this.orderId = "";
        this.timer = 14 * 20;
        this.navTimer = 0;
        double dx = this.getX() - (this.barPos.getX() + 0.5D);
        double dz = this.getZ() - (this.barPos.getZ() + 0.5D);
        double length = Math.sqrt(dx * dx + dz * dz);
        if (length < 0.1D) {
            dx = 1.0D;
            dz = 0.0D;
            length = 1.0D;
        }
        this.targetX = this.getX() + dx / length * 14.0D;
        this.targetZ = this.getZ() + dz / length * 14.0D;
        this.targetY = this.getY();
        this.updateNameTag();
    }

    /** Called by the bar logic right after the ordered product has been handed over. */
    public void onServed(ServerLevel level) {
        this.ordersDone++;
        this.orderId = "";
        this.state = State.PARTYING;
        this.timer = (9 + level.getRandom().nextInt(8)) * 20;
        this.updateNameTag();
    }

    /** A rowdy guest is thrown out of the bar. */
    public void throwOut(ServerLevel level) {
        level.sendParticles(ParticleTypes.POOF, this.getX(), this.getY() + 0.9D, this.getZ(),
                12, 0.3D, 0.3D, 0.3D, 0.02D);
        this.discard();
    }

    private void despawn(ServerLevel level) {
        level.sendParticles(ParticleTypes.POOF, this.getX(), this.getY() + 0.9D, this.getZ(),
                8, 0.3D, 0.3D, 0.3D, 0.02D);
        this.discard();
    }

    private void updateNameTag() {
        Component name;
        if (this.role != Role.CUSTOMER) {
            name = Component.translatable("entity.texasbar.staff." + this.role.id(), getNameComponent());
        } else if (this.rowdy) {
            name = Component.translatable("entity.texasbar.rowdy").withStyle(ChatFormatting.RED);
        } else {
            switch (this.state) {
                case ARRIVING -> name = Component.translatable("entity.texasbar.customer.arriving", getNameComponent());
                case WAITING -> {
                    MenuProduct product = getOrder();
                    name = Component.translatable("entity.texasbar.customer.wants", getNameComponent(),
                            product == null ? Component.empty() : product.displayName(),
                            String.valueOf(product == null ? 0 : product.price()));
                }
                case PARTYING -> name = Component.translatable("entity.texasbar.customer.party", getNameComponent());
                default -> name = Component.translatable("entity.texasbar.customer.leaving", getNameComponent());
            }
        }
        this.setCustomName(name);
        this.setCustomNameVisible(true);
    }

    // ------------------------------------------------------------------ interaction

    @Override
    public InteractionResult mobInteract(Player player, InteractionHand hand) {
        boolean clientSide = this.level().isClientSide;
        if (this.role != Role.CUSTOMER) {
            if (!clientSide && player instanceof ServerPlayer serverPlayer
                    && this.level() instanceof ServerLevel serverLevel) {
                BarManager.openMenu(serverLevel, serverPlayer, this.barPos);
            }
            return InteractionResult.sidedSuccess(clientSide);
        }
        if (clientSide) {
            return InteractionResult.SUCCESS;
        }
        if (!(this.level() instanceof ServerLevel serverLevel) || this.state != State.WAITING) {
            return InteractionResult.PASS;
        }
        BarData bar = BarSavedData.get(serverLevel).getBar(this.barPos);
        if (bar == null) {
            return InteractionResult.PASS;
        }
        if (this.rowdy) {
            BarManager.throwOutRowdy(serverLevel, bar, this, player);
            return InteractionResult.CONSUME;
        }
        MenuProduct product = getOrder();
        if (product == null) {
            return InteractionResult.PASS;
        }
        ItemStack held = player.getItemInHand(hand);
        if (held.is(product.item())) {
            held.shrink(1);
        } else {
            BarBlockEntity blockEntity = BarManager.getBlockEntity(serverLevel, this.barPos);
            if (blockEntity == null || !MenuProduct.removeOne(blockEntity.getStock(), product.item())) {
                player.displayClientMessage(Component.translatable("message.texasbar.out_of_stock", product.displayName())
                        .withStyle(ChatFormatting.RED), true);
                return InteractionResult.CONSUME;
            }
        }
        BarManager.serveCustomer(serverLevel, bar, this, product);
        return InteractionResult.CONSUME;
    }

    @Override
    public boolean hurt(DamageSource source, float amount) {
        // Bar NPCs are not meant to be killed.
        return false;
    }

    @Override
    public boolean isPushable() {
        return this.role == Role.CUSTOMER;
    }

    // ------------------------------------------------------------------ NBT

    @Override
    public void addAdditionalSaveData(CompoundTag tag) {
        super.addAdditionalSaveData(tag);
        tag.putString("TexasBarRole", this.role.id());
        tag.putLong("TexasBarPos", this.barPos.asLong());
        tag.putString("TexasBarState", this.state.name());
        tag.putString("TexasBarOrder", this.orderId);
        tag.putBoolean("TexasBarRowdy", this.rowdy);
        tag.putInt("TexasBarTimer", this.timer);
        tag.putInt("TexasBarWait", this.waitTimer);
        tag.putInt("TexasBarPatience", this.patience);
        tag.putDouble("TexasBarTX", this.targetX);
        tag.putDouble("TexasBarTY", this.targetY);
        tag.putDouble("TexasBarTZ", this.targetZ);
        tag.putInt("TexasBarName", this.nameIndex);
        tag.putInt("TexasBarOrders", this.ordersDone);
    }

    @Override
    public void readAdditionalSaveData(CompoundTag tag) {
        super.readAdditionalSaveData(tag);
        this.role = Role.byName(tag.getString("TexasBarRole"));
        this.barPos = BlockPos.of(tag.getLong("TexasBarPos"));
        try {
            this.state = State.valueOf(tag.getString("TexasBarState"));
        } catch (IllegalArgumentException exception) {
            this.state = State.LEAVING;
        }
        this.orderId = tag.getString("TexasBarOrder");
        this.rowdy = tag.getBoolean("TexasBarRowdy");
        this.timer = tag.getInt("TexasBarTimer");
        this.waitTimer = tag.getInt("TexasBarWait");
        this.patience = tag.getInt("TexasBarPatience");
        this.targetX = tag.getDouble("TexasBarTX");
        this.targetY = tag.getDouble("TexasBarTY");
        this.targetZ = tag.getDouble("TexasBarTZ");
        this.nameIndex = Math.abs(tag.getInt("TexasBarName")) % NAME_COUNT;
        this.ordersDone = tag.getInt("TexasBarOrders");
        this.lastX = this.getX();
        this.lastZ = this.getZ();
        this.updateNameTag();
    }
}
