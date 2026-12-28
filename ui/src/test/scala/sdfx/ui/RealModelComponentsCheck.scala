package sdfx.ui

import javafx.application.Platform
import javafx.embed.swing.SwingFXUtils
import javafx.scene.Scene
import javafx.scene.control.*
import javafx.scene.layout.{HBox, StackPane}
import javafx.stage.{Stage, Window}
import sdfx.core.config.{LocalizationPreferences, Settings}
import sdfx.core.model.DiffusionProfile
import sdfx.ui.i18n.LocalizationController
import sdfx.ui.view.{SettingsDialog, Theme}

import java.nio.file.{Files, Path}
import java.util.concurrent.{Callable, FutureTask, TimeUnit}
import javax.imageio.ImageIO
import scala.jdk.CollectionConverters.*

/** Opens the actual Settings dialog and edits paths in an isolated home. No model weights or worker needed. */
object RealModelComponentsCheck:
  def main(args: Array[String]): Unit =
    require(args.length == 1, "output-directory")
    val output = Files.createDirectories(Path.of(args(0)).toAbsolutePath)
    val run = new FutureTask[Unit](new Callable[Unit]:
      def call(): Unit = check(output))
    Platform.startup(() => { Platform.setImplicitExit(false); Platform.runLater(run) })
    try run.get(90, TimeUnit.SECONDS)
    finally Platform.exit()

  private def check(output: Path): Unit =
    val home = Files.createTempDirectory(output, "settings-")
    val file = home.resolve("config/settings.json")
    val settings = Settings(localization = LocalizationPreferences(pack = "builtin/ja_JP"))
    val language = new LocalizationController(home, Nil)
    val owner = new Stage()
    owner.setScene(new Scene(new StackPane(), 760, 500))
    Theme.apply(owner.getScene, settings.theme)
    owner.show()
    try
      require(language.apply(settings.localization).isEmpty, "Could not load Japanese labels")

      class Form(root: DialogPane):
        private def refresh(): Unit =
          language.localizer.sweepNow()
          root.applyCss()
          root.layout()
        refresh()
        private val tab = root.getContent.asInstanceOf[TabPane].getSelectionModel.getSelectedItem
        require(tab.getText == "モデルフォルダー", tab.getText)
        val pane = tab.getContent.lookup(".titled-pane").asInstanceOf[TitledPane]
        require(pane.getText == "モデルの構成ファイル" && !pane.isExpanded, "Expected a folded Japanese section")
        def snapshot(name: String): Unit =
          refresh()
          val image = SwingFXUtils.fromFXImage(root.getScene.snapshot(null), null)
          require(ImageIO.write(image, "png", output.resolve(name + ".png").toFile))
        def select(family: String): Unit =
          pane.setExpanded(true)
          refresh()
          val combo = pane.getContent.lookup(".combo-box").asInstanceOf[ComboBox[String]]
          val profile = DiffusionProfile.profiles.find(_.id == family).get
          combo.getSelectionModel.select(profile.label)
          refresh()
          require(combo.getValue == profile.label)
          val shown = combo.lookupAll(".text").asScala.collect { case t: javafx.scene.text.Text => t.getText }
          require(shown.contains(profile.label), s"Family name ${profile.label} is clipped: $shown")
          val fields = pane.getContent.lookupAll(".text-field").asScala
          require(fields.size == profile.slots.size, s"Incorrect fields for $family")
          fields.foreach { field =>
            val bounds = root.sceneToLocal(field.localToScene(field.getBoundsInLocal))
            require(bounds.getWidth > 100 && root.getLayoutBounds.contains(bounds), s"Clipped field in $family: $bounds")
          }
        private def row(label: String): HBox =
          pane.getContent.lookupAll(".label").asScala.collectFirst {
            case l: Label if l.getText == label => l.getParent.asInstanceOf[HBox]
          }.getOrElse(throw new AssertionError(s"Missing component $label"))
        def field(label: String): TextField = row(label).lookup(".text-field").asInstanceOf[TextField]
        def clear(label: String): Unit =
          row(label).getChildren.asScala.collectFirst { case b: Button if b.getText == "自動" => b }.get.fire()
          require(field(label).getText.isEmpty && field(label).getPromptText == "自動")
        def budget(expected: Int, next: Int): Unit =
          val tabs = root.getContent.asInstanceOf[TabPane]
          tabs.getSelectionModel.select(2)
          refresh()
          val engine = tabs.getSelectionModel.getSelectedItem.getContent
          require(engine.lookupAll(".label").asScala.exists {
            case label: Label => label.getText == "VRAM 使用量の目安（GiB）"
            case _ => false
          }, "Missing Japanese VRAM budget label")
          val spinner = engine.lookup(".spinner").asInstanceOf[Spinner[Integer]]
          require(spinner.getValue.intValue == expected)
          spinner.getValueFactory.setValue(Integer.valueOf(next))

      def edit(initial: Settings, button: ButtonType)(drive: Form => Unit): Option[Settings] =
        val dialog = new SettingsDialog(owner, initial, localization = Some(language))
        var failure: Option[Throwable] = None
        Platform.runLater(() => {
          val stage = Window.getWindows.asScala.collectFirst { case s: Stage if s.getOwner == owner => s }.get
          try
            val root = stage.getScene.getRoot.asInstanceOf[DialogPane]
            drive(new Form(root))
            root.lookupButton(button).asInstanceOf[Button].fire()
          catch case e: Throwable =>
            failure = Some(e)
            stage.close()
        })
        val result = dialog.showAndWait()
        failure.foreach(e => throw e)
        result

      val llm = "models/日本語/qwen_3_06b_base.safetensors"
      val vae = "models/vae/qwen_image_vae.safetensors"
      val t5 = "models/text_encoders/t5xxl.gguf"
      val saved = edit(settings, ButtonType.OK) { form =>
        form.snapshot("01-folded")
        form.select("anima")
        form.field("Qwen3 0.6B Base").setText(llm)
        form.field("Qwen Image VAE").setText(vae)
        form.snapshot("02-anima")
        DiffusionProfile.profiles.foreach(p => form.select(p.id))
        form.select("flux")
        form.field("T5-XXL").setText(t5)
        form.snapshot("03-flux")
        form.select("anima")
        require(form.field("Qwen3 0.6B Base").getText == llm && form.field("Qwen Image VAE").getText == vae)
        form.budget(0, 5)
        form.snapshot("05-vram-budget")
      }.get
      val expected = Map("anima" -> Map("llm" -> llm, "vae" -> vae), "flux" -> Map("t5xxl" -> t5))
      Settings.save(file, saved)
      val restored = Settings.load(file)
      require(restored.vulkanComponents == expected && restored.vulkanVramBudgetGib == 5)
      require(edit(restored, ButtonType.CANCEL) { form =>
        form.select("flux")
        form.clear("T5-XXL")
        form.budget(5, 2)
      }.isEmpty)
      val cleared = edit(restored, ButtonType.OK) { form =>
        form.select("flux")
        require(form.field("T5-XXL").getText == t5)
        form.select("anima")
        form.clear("Qwen3 0.6B Base")
        form.snapshot("04-automatic")
        form.clear("Qwen Image VAE")
        form.budget(5, 0)
      }.get
      Settings.save(file, cleared)
      require(Settings.load(file).vulkanComponents == expected.removed("anima"))
      require(Settings.load(file).vulkanVramBudgetGib == 0)
      println("PASS: Japanese settings, all model families, per-family overrides, cancel, save/reopen and automatic reset")
    finally
      language.localizer.stop()
      owner.close()
