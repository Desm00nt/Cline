package com.texasbar.command;

import com.mojang.brigadier.CommandDispatcher;
import com.mojang.brigadier.exceptions.CommandSyntaxException;
import com.mojang.brigadier.context.CommandContext;
import com.texasbar.bar.BarManager;
import com.texasbar.block.BarBlockEntity;
import com.texasbar.block.BarCounterBlock;
import com.texasbar.data.BarData;
import com.texasbar.data.BarSavedData;
import com.texasbar.data.StaffType;
import com.texasbar.registry.ModBlocks;
import com.texasbar.registry.ModItems;
import net.minecraft.commands.CommandSourceStack;
import net.minecraft.commands.Commands;
import net.minecraft.core.BlockPos;
import net.minecraft.core.Direction;
import net.minecraft.network.chat.Component;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.world.SimpleContainer;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.item.Items;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.LanternBlock;
import net.minecraft.world.level.block.state.BlockState;

/**
 * {@code /texasbar build} builds a ready saloon around the player: a floor, a back wall with side
 * walls, a roof with lanterns, the bar counter in front of the player, a starter stock and one
 * employee of every type. The front of the building is left open so that customers can walk in.
 */
public final class TexasBarCommand {
    /** The counter is placed this many blocks in front of the player. */
    private static final int COUNTER_DISTANCE = 3;
    /** The building extends from this many blocks behind the player to {@link #BACK} in front. */
    private static final int FRONT = 4;
    private static final int BACK = 9;
    private static final int HALF_WIDTH = 5;
    /** Inner height of the building in blocks; the roof sits one block higher. */
    private static final int HEIGHT = 4;

    private TexasBarCommand() {
    }

    public static void register(CommandDispatcher<CommandSourceStack> dispatcher) {
        dispatcher.register(Commands.literal("texasbar")
                .requires(source -> source.hasPermission(2))
                .then(Commands.literal("build").executes(TexasBarCommand::build)));
    }

    private static int build(CommandContext<CommandSourceStack> context) throws CommandSyntaxException {
        CommandSourceStack source = context.getSource();
        ServerPlayer player = source.getPlayerOrException();
        ServerLevel level = source.getLevel();
        Direction facing = player.getDirection();
        Direction side = facing.getClockWise();
        BlockPos origin = player.blockPosition();

        BlockState floor = Blocks.SPRUCE_PLANKS.defaultBlockState();
        BlockState wall = Blocks.OAK_PLANKS.defaultBlockState();
        BlockState post = Blocks.OAK_LOG.defaultBlockState();
        BlockState roof = Blocks.DARK_OAK_PLANKS.defaultBlockState();
        BlockState glass = Blocks.GLASS_PANE.defaultBlockState();
        BlockState air = Blocks.AIR.defaultBlockState();

        for (int forward = -FRONT; forward <= BACK; forward++) {
            for (int lateral = -HALF_WIDTH; lateral <= HALF_WIDTH; lateral++) {
                level.setBlock(at(origin, facing, side, forward, lateral, -1), floor, 3);
                for (int up = 0; up < HEIGHT; up++) {
                    BlockPos pos = at(origin, facing, side, forward, lateral, up);
                    if (!level.getBlockState(pos).isAir()) {
                        level.setBlock(pos, air, 3);
                    }
                }
                level.setBlock(at(origin, facing, side, forward, lateral, HEIGHT), roof, 3);
            }
        }

        // Back wall with a strip of windows.
        for (int lateral = -HALF_WIDTH; lateral <= HALF_WIDTH; lateral++) {
            for (int up = 0; up < HEIGHT; up++) {
                BlockState state = up == 2 && Math.abs(lateral) <= 3 ? glass : wall;
                level.setBlock(at(origin, facing, side, BACK, lateral, up), state, 3);
            }
        }
        // Side walls around the staff area.
        for (int forward = COUNTER_DISTANCE; forward < BACK; forward++) {
            for (int lateral : new int[]{-HALF_WIDTH, HALF_WIDTH}) {
                for (int up = 0; up < HEIGHT; up++) {
                    boolean window = up == 2 && forward >= COUNTER_DISTANCE + 2 && forward <= BACK - 2;
                    level.setBlock(at(origin, facing, side, forward, lateral, up), window ? glass : wall, 3);
                }
            }
        }
        // Corner posts.
        for (int forward : new int[]{-FRONT, BACK}) {
            for (int lateral : new int[]{-HALF_WIDTH, HALF_WIDTH}) {
                for (int up = 0; up < HEIGHT; up++) {
                    level.setBlock(at(origin, facing, side, forward, lateral, up), post, 3);
                }
            }
        }
        // Lanterns hanging from the roof.
        BlockState lantern = Blocks.LANTERN.defaultBlockState().setValue(LanternBlock.HANGING, true);
        for (int forward : new int[]{0, 6}) {
            for (int lateral : new int[]{-3, 3}) {
                level.setBlock(at(origin, facing, side, forward, lateral, HEIGHT - 1), lantern, 3);
            }
        }

        // The counter itself, turned towards the player.
        BlockPos counterPos = at(origin, facing, side, COUNTER_DISTANCE, 0, 0);
        level.setBlock(counterPos, ModBlocks.BAR_COUNTER.get().defaultBlockState()
                .setValue(BarCounterBlock.FACING, facing.getOpposite()), 3);

        BarBlockEntity blockEntity = BarManager.getBlockEntity(level, counterPos);
        if (blockEntity == null) {
            source.sendFailure(Component.translatable("message.texasbar.build_failed"));
            return 0;
        }
        fillStock(blockEntity);

        BarData bar = BarSavedData.get(level).getOrCreateBar(counterPos);
        for (StaffType type : StaffType.values()) {
            bar.setStaff(type, Math.max(1, bar.getStaff(type)));
        }
        BarManager.syncStaff(level, bar);

        source.sendSuccess(() -> Component.translatable("message.texasbar.bar_built"), true);
        return 1;
    }

    /** Puts a starter set of products and ingredients into the stock of the new bar. */
    private static void fillStock(BarBlockEntity blockEntity) {
        SimpleContainer stock = blockEntity.getStock();
        stock.setItem(0, new ItemStack(ModItems.BEER.get(), 16));
        stock.setItem(1, new ItemStack(ModItems.NACHOS.get(), 16));
        stock.setItem(2, new ItemStack(Items.WHEAT, 64));
        stock.setItem(3, new ItemStack(Items.GLASS_BOTTLE, 32));
        stock.setItem(4, new ItemStack(Items.CARROT, 32));
        stock.setChanged();
    }

    private static BlockPos at(BlockPos origin, Direction facing, Direction side, int forward, int lateral, int up) {
        return new BlockPos(
                origin.getX() + facing.getStepX() * forward + side.getStepX() * lateral,
                origin.getY() + up,
                origin.getZ() + facing.getStepZ() * forward + side.getStepZ() * lateral);
    }
}
