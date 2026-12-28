package sdfx.ui

import javafx.application.Platform
import javafx.embed.swing.SwingFXUtils
import javafx.scene.control.{Label, TextField, ToggleButton}
import javafx.stage.Stage
import sdfx.core.config.{AppHome, Settings}
import sdfx.core.gallery.GalleryItem
import sdfx.engine.AppServices
import sdfx.plugins.StandardPlugins
import sdfx.ui.vm.{Mode, UiState, WindowState}

import java.nio.file.{Files, Path}
import java.util.concurrent.{Callable, CountDownLatch, FutureTask, TimeUnit}
import javax.imageio.ImageIO
import scala.jdk.CollectionConverters.*

/** Mounted layout checks. No inference worker is launched. Optional second argument: an existing PNG to preview. */
object RealGenerationLayoutCheck:
  private def fx[A](body: => A): A =
    val task = new FutureTask[A](new Callable[A]:
      def call(): A = body)
    Platform.runLater(task)
    task.get(60, TimeUnit.SECONDS)

  def main(args: Array[String]): Unit =
    val output = Files.createDirectories(Path.of(args(0)).toAbsolutePath)
    val home = AppHome(Files.createTempDirectory(output, "layout-home-"))
    val source = Path.of(args.lift(1).getOrElse("core/src/test/resources/fixtures/pil_japanese.png")).toAbsolutePath
    require(Files.isRegularFile(source), s"Preview fixture does not exist: $source")
    val services = new AppServices(home, Settings(), dryRun = true, builtins = StandardPlugins.withOwnAxes,
      persistSettings = false, installShutdownHook = false)
    val ready = new CountDownLatch(1)
    Platform.startup(() => { Platform.setImplicitExit(false); ready.countDown() })
    require(ready.await(30, TimeUnit.SECONDS))
    var window: MainWindow = null
    try
      fx {
        val initial = UiState(window = WindowState(width = 1280, height = 800),
          dividers = Map("right" -> Seq(0.72)), expanded = Map("img2img.plugin.freeu" -> true))
        window = new MainWindow(new Stage(), services, initial, CliOptions())
        window.show()
      }
      def snapshot(file: String): Unit = fx {
        window.root.applyCss()
        window.root.layout()
        val image = SwingFXUtils.fromFXImage(window.scene.snapshot(null), null)
        require(ImageIO.write(image, "png", output.resolve(file).toFile))
      }
      def toggle(id: String): Unit = window.scene.lookup("#" + id).asInstanceOf[ToggleButton].fire()
      snapshot("basic.png")
      fx {
        require(!window.gallery.node.isManaged && !window.preview.actionNode.isManaged)
        require(window.state.dividers("right") == Seq(0.72))
        require(window.panels(Mode.Img2Img).sections("img2img.extensions").isExpanded)
        val panel = window.panels(Mode.Txt2Img)
        val vm = panel.vm
        val p = panel.prompts
        require(p.promptArea.isVisible && p.negativeArea.isVisible && window.statusBar.generateBtn.isVisible)
        val counters = p.view.lookupAll(".token-counter").asScala
        require(counters.size == 2 && counters.forall(_.isVisible))
        p.setClipCounterVisible(false)
        require(!counters.exists(_.isVisible))
        p.setClipCounterVisible(true)
        val last = panel.content.lookup("#generation-height-spinner-txt2img")
        require(last.localToScene(last.getBoundsInLocal).getMaxY <
          window.statusBar.node.localToScene(window.statusBar.node.getBoundsInLocal).getMinY,
          "Size controls appear below the visible area")
        Seq("extensions", "batch", "advanced", "script").foreach { key =>
          require(!panel.sections("txt2img." + key).isExpanded, s"Unexpectedly expanded $key")
        }
        val options = window.scene.lookup("#model-options")
        require(!options.isManaged)
        toggle("model-options-toggle")
        require(options.isManaged && options.isVisible)
        window.model.clipSkip.set(2)
        toggle("model-options-toggle")
        require(!options.isManaged && window.model.clipSkip.get == 2)
        p.promptArea.setText("ink drawing of a lighthouse")
        toggle("txt2img-prompt-options-toggle")
        require(p.view.lookup("#txt2img-prompt-options").isManaged)
        toggle("txt2img-prompt-options-toggle")
        require(vm.prompt.get == "ink drawing of a lighthouse")
        vm.batchCount.set(3)
        vm.batchSize.set(2)
        require(panel.sections("txt2img.batch").getGraphic.asInstanceOf[Label].getText == "× 6")
        val extensions = panel.sections("txt2img.extensions")
        extensions.setExpanded(true)
        val freeu = panel.sections("txt2img.plugin.freeu")
        val enabled = panel.plugins.form("freeu").get.props("enabled")
        enabled.set("true")
        require(extensions.getGraphic != null)
        val search = extensions.getContent.lookup("#extensions-filter-txt2img").asInstanceOf[TextField]
        search.setText("no such filter value")
        require(!freeu.isManaged)
        search.setText("freeu")
        require(freeu.isManaged)
        toggle("extensions-active-only-txt2img")
        enabled.set("false")
        require(!freeu.isManaged)
        enabled.set("true")
        freeu.setExpanded(true)
        extensions.setExpanded(false)
        require(enabled.get == "true" && !window.state.expanded("txt2img.extensions"))
        val metadata = sdfx.core.png.PngMetadata.readParameters(source)
        val item = GalleryItem(source, System.currentTimeMillis(), Files.size(source), metadata)
        window.galleryVM.addNewest(item)
        require(!window.gallery.generationChoice.isManaged && !window.gallery.saveZipButton.isManaged)
        window.galleryVM.beginGeneration("layout-check")
        window.galleryVM.addResult("layout-check", item)
        require(window.gallery.generationChoice.isManaged && window.gallery.saveZipButton.isManaged)
        window.preview.show(source, metadata)
        require(window.gallery.node.isManaged && window.preview.actionNode.isManaged && !window.preview.detailsOpen.get)
        window.galleryVM.query.set("impossible-filter")
        require(window.gallery.node.isManaged && window.galleryVM.filtered.isEmpty)
        window.galleryVM.query.set("")
      }
      val deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(20)
      while fx(window.preview.zoom.image == null) && System.nanoTime() < deadline do Thread.sleep(50)
      require(fx(window.preview.zoom.image != null))
      snapshot("result.png")
      fx {
        toggle("preview-details-toggle")
        require(window.preview.detailsOpen.get)
        toggle("model-options-toggle")
        toggle("txt2img-prompt-options-toggle")
      }
      snapshot("details.png")
      fx {
        toggle("preview-details-toggle")
        require(!window.preview.detailsOpen.get && window.state.dividers("right").nonEmpty)
        val panel = window.panels(Mode.Txt2Img)
        panel.sections("txt2img.extensions").setExpanded(true)
        window.root.applyCss()
        window.root.layout()
        panel.node.setVvalue(1)
      }
      snapshot("extensions.png")
      require(services.supervisor.pid.isEmpty)
      println("PASS: basic layout, disclosures, active settings, extension filters, gallery and preview")
    finally
      if window != null then fx { window.dispose(); window.stage.close() }
      services.shutdown()
      Platform.exit()
