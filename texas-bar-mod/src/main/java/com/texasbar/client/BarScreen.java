package com.texasbar.client;

import com.texasbar.TexasBarMod;
import com.texasbar.data.StaffType;
import com.texasbar.data.UpgradeType;
import com.texasbar.menu.BarMenu;
import net.minecraft.client.Minecraft;
import net.minecraft.client.gui.GuiGraphics;
import net.minecraft.client.gui.components.Button;
import net.minecraft.client.gui.components.Tooltip;
import net.minecraft.client.gui.screens.inventory.AbstractContainerScreen;
import net.minecraft.network.chat.Component;
import net.minecraft.resources.ResourceLocation;
import net.minecraft.world.entity.player.Inventory;
import net.minecraft.world.inventory.Slot;

/**
 * The management screen of a bar.
 *
 * <p>The window is 176x240. Layout (y from the top of the window): a wooden header with the title and
 * the open/closed switch, the 9 stock slots, a 2x5 grid of staff/upgrade buttons with the withdraw
 * button in the last cell, the status line and the player inventory.</p>
 *
 * <p>The texture only contains the frame, the header and the separators. The slot cells are drawn by
 * {@link #renderBg} at the positions of the real slots, so they always coincide with them.</p>
 */
public class BarScreen extends AbstractContainerScreen<BarMenu> {
    private static final ResourceLocation TEXTURE =
            new ResourceLocation(TexasBarMod.MODID, "textures/gui/bar_menu.png");

    private static final int GRID_X = 7;
    private static final int GRID_Y = 47;
    private static final int GRID_STEP_X = 82;
    private static final int GRID_STEP_Y = 21;
    private static final int BUTTON_WIDTH = 80;
    private static final int BUTTON_HEIGHT = 20;
    private static final int STATUS_Y = 153;

    // Colours of a slot cell, the same as in the vanilla container screens.
    private static final int SLOT_LIGHT = 0xFFFFFFFF;
    private static final int SLOT_DARK = 0xFF373737;
    private static final int SLOT_FILL = 0xFF8B8B8B;
    private static final int TITLE_COLOR = 0xFFE9D8B0;

    private final Button[] actionButtons = new Button[BarMenu.ACTION_BUTTONS];
    private Button withdrawButton;
    private Button openButton;
    private int lastSignature = Integer.MIN_VALUE;

    public BarScreen(BarMenu menu, Inventory inventory, Component title) {
        super(menu, inventory, title);
        this.imageWidth = 176;
        this.imageHeight = 240;
        this.titleLabelX = 8;
        this.titleLabelY = 10;
    }

    @Override
    protected void init() {
        super.init();
        // Keep the whole window on screen when the game window is smaller than the default layout expects.
        this.leftPos = Math.max(0, (this.width - this.imageWidth) / 2);
        this.topPos = Math.max(0, (this.height - this.imageHeight) / 2);
        for (int i = 0; i < this.actionButtons.length; i++) {
            final int id = i;
            this.actionButtons[i] = this.addRenderableWidget(Button.builder(Component.empty(),
                            button -> this.clickButton(id))
                    .bounds(this.leftPos + GRID_X + (i % 2) * GRID_STEP_X,
                            this.topPos + GRID_Y + (i / 2) * GRID_STEP_Y, BUTTON_WIDTH, BUTTON_HEIGHT)
                    .build());
        }
        this.withdrawButton = this.addRenderableWidget(Button.builder(Component.translatable("gui.texasbar.withdraw"),
                        button -> this.clickButton(BarMenu.BTN_WITHDRAW))
                .bounds(this.leftPos + GRID_X + GRID_STEP_X, this.topPos + GRID_Y + 4 * GRID_STEP_Y,
                        BUTTON_WIDTH, BUTTON_HEIGHT)
                .build());
        this.openButton = this.addRenderableWidget(Button.builder(Component.empty(),
                        button -> this.clickButton(BarMenu.BTN_TOGGLE_OPEN))
                .bounds(this.leftPos + 121, this.topPos + 4, 48, BUTTON_HEIGHT)
                .build());
        this.lastSignature = Integer.MIN_VALUE;
        this.refreshButtons();
    }

    private void clickButton(int id) {
        Minecraft minecraft = Minecraft.getInstance();
        if (minecraft.gameMode != null) {
            minecraft.gameMode.handleInventoryButtonClick(this.menu.containerId, id);
        }
    }

    @Override
    protected void containerTick() {
        super.containerTick();
        this.refreshButtons();
    }

    /** Updates the button labels and tooltips, but only when one of the bar numbers has changed. */
    private void refreshButtons() {
        int signature = 1;
        for (int i = 0; i < BarMenu.DATA_COUNT; i++) {
            signature = signature * 31 + this.menu.getData(i);
        }
        if (signature == this.lastSignature) {
            return;
        }
        this.lastSignature = signature;

        StaffType[] staffTypes = StaffType.values();
        for (int i = 0; i < staffTypes.length; i++) {
            StaffType type = staffTypes[i];
            int hired = this.menu.getData(BarMenu.DATA_STAFF_BASE + i);
            boolean maxed = hired >= type.max();
            Button button = this.actionButtons[i];
            button.setMessage(Component.translatable(type.translationKey())
                    .append(Component.literal(" " + hired + "/" + type.max())));
            button.active = !maxed;
            button.setTooltip(Tooltip.create(Component.translatable(type.descriptionKey())
                    .append(Component.literal("\n"))
                    .append(costLine(maxed, type.nextCost(hired)))));
        }

        UpgradeType[] upgradeTypes = UpgradeType.values();
        for (int i = 0; i < upgradeTypes.length; i++) {
            UpgradeType type = upgradeTypes[i];
            int level = this.menu.getData(BarMenu.DATA_UPGRADE_BASE + i);
            boolean maxed = level >= type.maxLevel();
            Button button = this.actionButtons[BarMenu.STAFF_BUTTONS + i];
            button.setMessage(Component.translatable(type.translationKey())
                    .append(Component.literal(" " + level + "/" + type.maxLevel())));
            button.active = !maxed;
            button.setTooltip(Tooltip.create(Component.translatable(type.descriptionKey())
                    .append(Component.literal("\n"))
                    .append(costLine(maxed, type.nextCost(level)))));
        }

        this.withdrawButton.active = this.menu.getData(BarMenu.DATA_CASH) > 0;
        boolean open = this.menu.getData(BarMenu.DATA_OPEN) != 0;
        this.openButton.setMessage(Component.translatable(open ? "gui.texasbar.open" : "gui.texasbar.closed"));
        this.openButton.setTooltip(Tooltip.create(
                Component.translatable(open ? "gui.texasbar.toggle_open" : "gui.texasbar.toggle_closed")));
    }

    private static Component costLine(boolean maxed, int cost) {
        return maxed
                ? Component.translatable("gui.texasbar.maxed")
                : Component.translatable("gui.texasbar.cost", String.valueOf(cost));
    }

    @Override
    protected void renderBg(GuiGraphics graphics, float partialTick, int mouseX, int mouseY) {
        graphics.blit(TEXTURE, this.leftPos, this.topPos, 0, 0, this.imageWidth, this.imageHeight);
        for (Slot slot : this.menu.slots) {
            drawSlot(graphics, this.leftPos + slot.x - 1, this.topPos + slot.y - 1);
        }
    }

    /** Draws one 18x18 cell; the 16x16 item area starts one pixel to the right and below. */
    private static void drawSlot(GuiGraphics graphics, int x, int y) {
        graphics.fill(x, y, x + 18, y + 18, SLOT_LIGHT);
        graphics.fill(x, y, x + 18, y + 1, SLOT_DARK);
        graphics.fill(x, y, x + 1, y + 18, SLOT_DARK);
        graphics.fill(x + 1, y + 1, x + 17, y + 17, SLOT_FILL);
        graphics.fill(x + 17, y, x + 18, y + 1, SLOT_FILL);
        graphics.fill(x, y + 17, x + 1, y + 18, SLOT_FILL);
    }

    @Override
    protected void renderLabels(GuiGraphics graphics, int mouseX, int mouseY) {
        graphics.drawString(this.font, this.title, this.titleLabelX, this.titleLabelY, TITLE_COLOR, false);
        Component status = Component.translatable("gui.texasbar.info",
                String.valueOf(this.menu.getData(BarMenu.DATA_CASH)),
                String.valueOf(this.menu.getData(BarMenu.DATA_REPUTATION)),
                String.valueOf(this.menu.getData(BarMenu.DATA_PARTY)));
        graphics.drawString(this.font, status, 8, STATUS_Y, 0x404040, false);
    }

    @Override
    public void render(GuiGraphics graphics, int mouseX, int mouseY, float delta) {
        this.renderBackground(graphics);
        super.render(graphics, mouseX, mouseY, delta);
        this.renderTooltip(graphics, mouseX, mouseY);
    }
}
