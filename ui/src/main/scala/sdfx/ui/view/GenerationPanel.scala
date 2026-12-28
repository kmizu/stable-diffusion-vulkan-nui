package sdfx.ui.view

import javafx.geometry.Insets
import javafx.scene.{Node, Parent}
import javafx.scene.control.*
import javafx.scene.layout.{GridPane, HBox, Priority, VBox}
import javafx.beans.property.LongProperty
import javafx.beans.property.{SimpleBooleanProperty, SimpleStringProperty}
import javafx.stage.DirectoryChooser
import scala.util.control.NonFatal
import sdfx.ui.vm.{GenerationVM, Mode, PluginsVM}

private[ui] object GenerationBatchPresentation:
  def summary(size: Int,count: Int): String =
    val total=size * count
    s"$size ${if size==1 then "image" else "images"} per run × $count ${if count==1 then "run" else "runs"} = $total ${if total==1 then "image" else "images"}"
  val sizeTip = "Batch size: images per run; the engine may process them sequentially or in parallel"

/** The scrollable parameter form of one generation tab. */
final class GenerationPanel(
    ctx: UiContext,
    val vm: GenerationVM,
    val plugins: PluginsVM,
    expanded: Map[String, Boolean],
    lastSeed: () => Long,
    openPayload: Mode => Unit,
    openPresets: Mode => Unit,
    openStates: Mode => Unit = _ => ()
):
  val mode: Mode = vm.mode
  /** Titled panes by persistence key ("<mode>.<section>"). */
  val sections = scala.collection.mutable.LinkedHashMap.empty[String, TitledPane]
  private val presetLongFields = scala.collection.mutable.LinkedHashMap.empty[String, (TextField, LongProperty)]
  private def presetSpinner(field: String, row: HBox): Unit =
    row.getChildren.toArray.collectFirst { case s: Spinner[?] =>
      s.asInstanceOf[Spinner[Integer]]
    }.foreach { spinner =>
      spinner.setId(s"generation-$field-spinner-${mode.key}")
    }

  private def allSpinners(root: Node): Vector[Spinner[?]] =
    val seen = scala.collection.mutable.HashSet.empty[Node]
    val found = Vector.newBuilder[Spinner[?]]
    def walk(node: Node): Unit =
      if node != null && !seen(node) then
        seen += node
        node match
          case spinner: Spinner[?] => found += spinner
          case _ => ()
        node match
          case pane: TitledPane => walk(pane.getContent)
          case pane: ScrollPane => walk(pane.getContent)
          case pane: TabPane => pane.getTabs.forEach(tab => walk(tab.getContent))
          case pane: Accordion => pane.getPanes.forEach(child => walk(child))
          case pane: SplitPane => pane.getItems.forEach(child => walk(child))
          case _ => ()
        node match
          case parent: Parent => parent.getChildrenUnmodifiable.forEach(child => walk(child))
          case _ => ()
    walk(root)
    found.result()

  /** Validate every destination numeric editor before committing any bound value. */
  def commitPresetEditors(): Either[String, Unit] =
    val spinners = allSpinners(content)
    val numeric = spinners.zipWithIndex.foldLeft[Either[String, Vector[() => Unit]]](Right(Vector.empty)) {
      (result, entry) => result.flatMap { accepted =>
        val (spinner, index) = entry
        val raw = spinner.getEditor.getText
        val name = Option(spinner.getId).getOrElse(s"numeric editor ${index + 1}")
        spinner.getValueFactory match
          case factory: SpinnerValueFactory.IntegerSpinnerValueFactory =>
            raw.trim.toIntOption match
              case None => Left(s"Invalid $name number: '$raw'")
              case Some(value) if value < factory.getMin || value > factory.getMax =>
                Left(s"Invalid $name number: '$raw' is outside the editor range")
              case Some(value) if factory.getAmountToStepBy > 0 &&
                  (value.toLong - factory.getMin.toLong) % factory.getAmountToStepBy.toLong != 0 =>
                Left(s"Invalid $name number: '$raw' is outside the editor step")
              case Some(value) =>
                val converted = try Option(factory.getConverter.fromString(raw))
                  catch case NonFatal(_) => None
                converted match
                  case Some(parsed) if parsed.intValue == value =>
                    Right(accepted :+ (() => factory.setValue(parsed)))
                  case _ => Left(s"Invalid $name number: '$raw'")
          case factory: SpinnerValueFactory.DoubleSpinnerValueFactory =>
            val converted = try Option(factory.getConverter.fromString(raw))
              catch case NonFatal(_) => None
            converted match
              case Some(parsed) if java.lang.Double.isFinite(parsed.doubleValue) &&
                  parsed.doubleValue >= factory.getMin && parsed.doubleValue <= factory.getMax =>
                Right(accepted :+ (() => factory.setValue(parsed)))
              case Some(parsed) if java.lang.Double.isFinite(parsed.doubleValue) =>
                Left(s"Invalid $name number: '$raw' is outside the editor range")
              case _ => Left(s"Invalid $name number: '$raw'")
          case _ => Right(accepted)
      }
    }
    val all = presetLongFields.foldLeft(numeric) { case (result, (name, (field, property))) =>
      result.flatMap { accepted =>
        val raw = field.getText
        raw.trim.toLongOption match
          case None => Left(s"Invalid $name number: '$raw'")
          case Some(value) => Right(accepted :+ (() => property.set(value)))
      }
    }
    all.map(changes => changes.foreach(_()))

  /** Discard only successfully restored numeric fields' uncommitted editor text. */
  def resetPresetEditorDrafts(owners: Set[AnyRef]): Unit =
    W.resetNumericDrafts(owners)
    presetLongFields.values.foreach { (field, property) =>
      if owners.contains(property) then field.setText(property.get.toString)
    }
  private def isExpanded(key: String, default: Boolean) = expanded.getOrElse(s"${mode.key}.$key", default)
  private def track(key: String, p: TitledPane): TitledPane =
    sections(s"${mode.key}.$key") = p
    p

  private def group(key: String, title: String, body: Node, initiallyOpen: Boolean = false): TitledPane =
    val pane = track(key, W.section(title, body, isExpanded(key, initiallyOpen)))
    pane.setId(s"${mode.key}-$key-section")
    pane

  /** Keep settings that change a run visible even when their editors are folded away. */
  private def summary(pane: TitledPane, text: String): Unit =
    if text.isEmpty then
      pane.setGraphic(null)
      pane.getStyleClass.remove("section-active")
    else
      val badge = W.label(text, "pill-badge")
      badge.setMaxWidth(200)
      W.tip(badge, text)
      pane.setGraphic(badge)
      pane.setContentDisplay(ContentDisplay.RIGHT)
      if !pane.getStyleClass.contains("section-active") then pane.getStyleClass.add("section-active")

  val prompts = new PromptEditor(ctx, vm.prompt, vm.negativePrompt, mode.key, vm.promptStyles, vm.manualLoras)
  val wdBatchEnabled = new SimpleBooleanProperty(false)
  val wdBatchInput = new SimpleStringProperty("")
  val wdBatchOutputName = new SimpleStringProperty("")
  val imgFolderEnabled = new SimpleBooleanProperty(false)
  val imgFolderInput = new SimpleStringProperty("")

  private def imgFolderSection: Node =
    val enabled = new CheckBox("Process every image in a folder")
    enabled.setId("img2img-folder-enabled")
    enabled.selectedProperty.bindBidirectional(imgFolderEnabled)
    val input = W.textField(imgFolderInput)
    input.setId("img2img-folder-input")
    val browse = W.iconButton("…", "Choose an input image folder") {
      val chooser = new DirectoryChooser()
      chooser.setTitle("Choose Img2Img image folder")
      Option(chooser.showDialog(ctx.stage)).foreach(f => imgFolderInput.set(f.getAbsolutePath))
    }
    input.disableProperty.bind(imgFolderEnabled.not())
    browse.disableProperty.bind(imgFolderEnabled.not())
    val note = W.label("Images are inspected when the queued job starts. Each image uses the current settings and extensions. Outputs use the normal Img2Img output folder.", "hint")
    note.setWrapText(true)
    W.card("Img2Img folder", W.form().full(enabled).full(note)
      .add("Image folder", W.hbox(6, W.hgrow(input), browse), "Folder containing input images").grid)

  private def wdBatchSection: Node =
    val enabled = new CheckBox("Interrogate each image with WD v3 before Img2Img")
    enabled.setId("wd-batch-enabled")
    enabled.selectedProperty.bindBidirectional(wdBatchEnabled)
    val input = W.textField(wdBatchInput)
    input.setId("wd-batch-input")
    val browse = W.iconButton("…", "Choose an input image folder") {
      val chooser = new DirectoryChooser()
      chooser.setTitle("Choose WD batch image folder")
      Option(chooser.showDialog(ctx.stage)).foreach(f => wdBatchInput.set(f.getAbsolutePath))
    }
    val output = W.textField(wdBatchOutputName)
    output.setId("wd-batch-output-name")
    input.disableProperty.bind(wdBatchEnabled.not())
    browse.disableProperty.bind(wdBatchEnabled.not())
    output.disableProperty.bind(wdBatchEnabled.not())
    val note = W.label("Partial support: local WD v3 only. Configure its model and tags in Settings, then restart. Images are inspected when the queued job starts; results go into a new folder under Outputs. Scripts, extensions, LoRA and ControlNet are not supported.", "hint")
    note.setWrapText(true)
    val fields = W.form().full(enabled).full(note)
      .add("Image folder", W.hbox(6, W.hgrow(input), browse), "Images to interrogate and process")
      .add("New output folder", output, "A new folder name under Outputs; existing folders are never replaced")
    W.card("WD v3 batch (partial)", fields.grid)

  // ---- validation banner -------------------------------------------------------------------------------
  private val problems = new VBox(2)
  problems.getStyleClass.add("problems")
  private def refreshProblems(): Unit =
    problems.getChildren.setAll(vm.problems.toArray(Array.empty[String]).toSeq.map(p => W.label(s"⚠  $p", "problem"))*)
    problems.setVisible(!vm.problems.isEmpty)
    problems.setManaged(!vm.problems.isEmpty)
  vm.problems.addListener((_: javafx.collections.ListChangeListener.Change[? <: String]) => refreshProblems())
  refreshProblems()

  // ---- img2img / inpaint inputs ------------------------------------------------------------------------
  val initDrop: Option[ImageDropZone] = Option.when(mode == Mode.Img2Img)(new ImageDropZone(ctx, vm.initImage, "Init image", 280))
  private val differenceForm = Option.when(mode == Mode.Inpaint)(plugins.form("inpaint_difference")).flatten
  private val differenceInputs = differenceForm.map(f => new sdfx.ui.vm.InpaintDifferenceInputs(vm.initImage,
    f.props("enabled"), f.props("painted_path"), f.props("altered_path"),
    path => scala.util.Try(java.nio.file.Files.isRegularFile(java.nio.file.Path.of(path))).getOrElse(false)))
  val mask: Option[MaskCanvas] = Option.when(mode == Mode.Inpaint)(
    new MaskCanvas(ctx, differenceInputs.map(_.painted).getOrElse(vm.initImage), vm.hasMask))
  val difference: Option[InpaintDifferenceControls] = for
    form <- differenceForm
    inputs <- differenceInputs
  yield new InpaintDifferenceControls(ctx, vm, form, inputs)
  differenceForm.foreach { form =>
    def updatePaint(): Unit = mask.foreach { canvas =>
      canvas.node.setVisible(!form.isActive)
      canvas.node.setManaged(!form.isActive)
    }
    form.props("enabled").addListener((_, _, _) => updatePaint())
    updatePaint()
  }

  private def denoiseRow(f: W.Form) =
    f.add("Denoising", W.doubleSlider(vm.denoise, 0, 1, 0.01), "How much the image may change: 0 = keep, 1 = ignore the init image")

  private def imageSection: Option[Node] = mode match
    case Mode.Txt2Img => None
    case Mode.Img2Img =>
      val f = W.form()
        .add("Resize mode", W.indexCombo(GenerationVM.ResizeModes, vm.resizeMode), "How the init image is fitted to the target size")
      denoiseRow(f)
      Some(W.card("Init image", initDrop.get.node, f.grid))
    case Mode.Inpaint =>
      val f = W.form()
        .add("Mask blur", W.intSlider(vm.maskBlur, 0, 64), "Feathering of the mask edge in pixels")
        .add("Mask mode", W.indexCombo(Seq("Inpaint masked", "Inpaint not masked"), boolIndex(vm.maskInvert)), "Regenerate the painted area or everything else")
        .add("Inpaint area", W.indexCombo(Seq("Whole picture", "Only masked"), boolIndex(vm.inpaintFullRes)), "Only masked: crop around the mask, generate at full resolution and paste back")
      denoiseRow(f)
      val maskSettings = W.form()
        .add("Masked content", W.indexCombo(GenerationVM.MaskedContent, vm.inpaintingFill), "What the masked area starts from: original keeps the colors, latent noise invents new content")
        .add("Padding", W.intSlider(vm.inpaintPadding, 0, 256, 4), "Context pixels around the mask for 'Only masked'")
        .add("Resize mode", W.indexCombo(GenerationVM.ResizeModes, vm.resizeMode), "How the image is fitted to the target size")
      Some(W.card("Inpaint", (difference.toSeq.map(_.node) ++ Seq(mask.get.node, f.grid,
        group("maskSettings", "Mask settings", maskSettings.grid)))*))

  private def boolIndex(b: javafx.beans.property.BooleanProperty) =
    val ip = new javafx.beans.property.SimpleIntegerProperty(if b.get then 1 else 0)
    ip.addListener((_, _, v) => b.set(v.intValue == 1))
    b.addListener((_, _, v) => ip.set(if v then 1 else 0))
    ip

  // ---- sampling ----------------------------------------------------------------------------------------
  private def sampling: Node =
    val sampler = W.combo(ctx.catalog.samplers, vm.sampler)
    val sched = W.combo(ctx.catalog.schedulers, vm.scheduler)
    sampler.setMinWidth(60)
    sched.setMinWidth(60)
    W.tip(sampler, "Sampling method (only samplers the engine supports are listed)")
    W.tip(sched, "Noise schedule (Automatic = the sampler's default)")
    val row = new GridPane()
    row.setHgap(8)
    val c = new javafx.scene.layout.ColumnConstraints()
    c.setPercentWidth(55)
    val c2 = new javafx.scene.layout.ColumnConstraints()
    c2.setPercentWidth(45)
    row.getColumnConstraints.addAll(c, c2)
    row.add(sampler, 0, 0)
    row.add(sched, 1, 0)
    val stepsRow = W.intSlider(vm.steps, 1, 150)
    presetSpinner("steps", stepsRow)
    val f = W.form()
      .add("Sampler", row)
      .add("Steps", stepsRow, "Number of denoising steps (20–30 is typical)")
      .add("CFG Scale", W.doubleSlider(vm.cfgScale, 1, 30, 0.5), "How strongly the prompt is followed (5–8 is typical)")
    size(f)
    seed(f)
    W.card("Generation settings", f.grid)

  private def size(f: W.Form): Unit =
    val swap = W.vectorButton(Icons.swap(14), "Swap width and height") {
      val w = vm.width.get
      vm.width.set(vm.height.get)
      vm.height.set(w)
    }
    val presets = new MenuButton()
    presets.setGraphic(Icons.grid(14))
    presets.getStyleClass.add("icon-button")
    // Keep the slider and numeric fields aligned despite the menu's arrow.
    Seq(swap, presets).foreach { button =>
      button.setMinWidth(60)
      button.setPrefWidth(60)
      button.setMaxWidth(60)
    }
    W.tip(presets, "Size presets (SD1.5: 512–768, SDXL: ~1 megapixel)")
    GenerationVM.SizePresets.foreach { (w, h) =>
      val mi = new MenuItem(s"$w × $h")
      mi.setOnAction(_ =>
        vm.width.set(w)
        vm.height.set(h)
      )
      presets.getItems.add(mi)
    }
    val widthRow = W.intSlider(vm.width, 64, 2048, 8, 65536, 1)
    val heightRow = W.intSlider(vm.height, 64, 2048, 8, 65536, 1)
    presetSpinner("width", widthRow)
    presetSpinner("height", heightRow)
    f.add("Width", W.hbox(6, W.hgrow(widthRow), swap), "Image width (any size; generated rounded up to a multiple of 8)")
      .add("Height", W.hbox(6, W.hgrow(heightRow), presets), "Image height (any size; generated rounded up to a multiple of 8)")

  private def batch: TitledPane =
    val batchSummary = W.label("", "hint")
    batchSummary.setId("batch-summary")
    batchSummary.setWrapText(true)
    val f = W.form()
      .add("Batch count", W.intSpinner(vm.batchCount, 1, 100), "Batch count: how many batches to run one after another")
      .add("Batch size", W.intSpinner(vm.batchSize, 1, 16), GenerationBatchPresentation.sizeTip)
      .add("Total", batchSummary)
    val body = new VBox(8, f.grid)
    if mode == Mode.Img2Img then body.getChildren.addAll(imgFolderSection, wdBatchSection)
    val pane = group("batch", "Batch", body)
    def refreshBatchSummary(): Unit =
      batchSummary.setText(GenerationBatchPresentation.summary(vm.batchSize.get, vm.batchCount.get))
      val total = vm.batchSize.get * vm.batchCount.get
      val labels = Seq(Option.when(total > 1)(s"× $total"), Option.when(imgFolderEnabled.get)("Folder"),
        Option.when(wdBatchEnabled.get)("WD v3")).flatten
      summary(pane, labels.mkString(" · "))
    vm.batchSize.addListener((_, _, _) => refreshBatchSummary())
    vm.batchCount.addListener((_, _, _) => refreshBatchSummary())
    wdBatchEnabled.addListener((_, _, _) => refreshBatchSummary())
    imgFolderEnabled.addListener((_, _, _) => refreshBatchSummary())
    refreshBatchSummary()
    pane

  private def seed(f: W.Form): Unit =
    val field = W.longField(vm.seed)
    presetLongFields("Seed") = (field, vm.seed)
    W.tip(field, "Seed (-1 = random)")
    val dice = W.vectorButton(Icons.dice(14), "Random seed (-1)")(vm.seed.set(-1))
    val recycle = W.vectorButton(Icons.recycle(14), "Reuse the seed of the last image")(if lastSeed() >= 0 then vm.seed.set(lastSeed()) else ctx.info("No image generated yet"))
    f.add("Seed", W.hbox(6, W.hgrow(field), dice, recycle))

  private def variationSection: TitledPane =
    val sub = W.longField(vm.subseed)
    presetLongFields("Variation seed") = (sub, vm.subseed)
    val variationToggle = W.check("Enable variation", vm.variationEnabled)
    variationToggle.setId(s"variation-enabled-${mode.key}")
    val variation = W.form()
      .full(variationToggle)
      .add("Var. seed", W.hbox(6, W.hgrow(sub), W.vectorButton(Icons.dice(14), "Random variation seed (-1)")(vm.subseed.set(-1))), "Variation seed mixed into the main seed")
      .add("Strength", W.doubleSlider(vm.subseedStrength, 0, 1, 0.01), "0 = only the main seed, 1 = only the variation seed")
      .full(W.label("Values are retained while variation is disabled and used again when enabled.", "hint"))
    val varPane = track("variation", W.section("Variation seed", variation.grid, isExpanded("variation", false)))
    varPane.setId(s"variation-section-${mode.key}")
    varPane.getStyleClass.add("subsection")
    varPane

  private def payloadSection: TitledPane =
    val open = W.button("Inspect latest API payload", "Open this mode's latest captured request in the shared inspector") {
      openPayload(mode)
    }
    open.setId(s"payload-open-${mode.key}")
    val hint = W.label("Inspect the submitted native request body, context and optional image diagnostic. Captures remain in memory only.", "hint")
    hint.setWrapText(true)
    val pane = W.section("API payload", new VBox(7, hint, open), isExpanded("apiPayload", false))
    pane.setId(s"payload-entry-${mode.key}")
    pane

  private def presetsSection: TitledPane =
    val open = W.button("Open native presets", "Save, apply, inspect and import preset data") {
      openPresets(mode)
    }
    open.setId(s"presets-open-${mode.key}")
    val pane = W.section("Settings presets", new VBox(7,
      W.label("Config Presets and Preset Utilities", "hint"), open), isExpanded("presets", false))
    pane.setId(s"presets-entry-${mode.key}")
    pane

  private def advanced: TitledPane =
    val states = W.button("Named generation states…", "Save or restore a complete named settings snapshot") { openStates(mode) }
    states.setGraphic(Icons.save(13))
    states.setGraphicTextGap(6)
    states.setId(s"generation-states-open-${mode.key}")
    val variation = variationSection
    val presets = track("presets", presetsSection)
    val payload = track("apiPayload", payloadSection)
    val pane = group("advanced", "Advanced", new VBox(8, variation, states, presets, payload),
      Seq(variation, presets, payload).exists(_.isExpanded))
    def refresh(): Unit =
      val active = vm.variationEnabled.get && vm.subseedStrength.get > 0
      summary(pane, if active then "Variation seed" else "")
    vm.variationEnabled.addListener((_, _, _) => refresh())
    vm.subseedStrength.addListener((_, _, _) => refresh())
    refresh()
    pane

  private def script: TitledPane =
    val pane = group("script", "Script", PluginForm.scriptSection(ctx, plugins))
    def refresh(): Unit = summary(pane, plugins.form(plugins.selectedScript.get).fold("")(_.plugin.name))
    plugins.selectedScript.addListener((_, _, _) => refresh())
    refresh()
    pane

  private def extensions: Option[TitledPane] =
    val alwaysOnEntries = plugins.alwaysOnForms.filterNot(f => Set("hires_fix_tweaks", "inpaint_difference")(f.plugin.id)).map { f =>
      val key = s"plugin.${f.plugin.id}"
      val pane = track(key, PluginForm.alwaysOnSection(ctx, f, isExpanded(key, false)))
      (f, pane)
    }
    Option.when(alwaysOnEntries.nonEmpty) {
      val filterField = new TextField()
      filterField.setId(s"extensions-filter-${mode.key}")
      filterField.setPromptText("Filter extensions…")
      val activeOnlyBtn = new ToggleButton("Active only")
      activeOnlyBtn.setId(s"extensions-active-only-${mode.key}")
      activeOnlyBtn.getStyleClass.add("pill-toggle")
      val empty = W.label("No matching extensions", "hint")
      val body = new VBox(6, W.hbox(8, W.hgrow(filterField), activeOnlyBtn), empty)
      alwaysOnEntries.foreach(e => body.getChildren.add(e._2))
      val groupPane = group("extensions", "Extensions", body, alwaysOnEntries.exists(_._2.isExpanded))
      groupPane.getStyleClass.add("extensions-group")
      val active = scala.collection.mutable.Set.from(alwaysOnEntries.collect { case (form, _) if form.isActive => form })
      def refreshExtensions(): Unit =
        summary(groupPane, if active.isEmpty then "" else s"${active.size} active")
        val q = Option(filterField.getText).getOrElse("").trim.toLowerCase(java.util.Locale.ROOT)
        val onlyActive = activeOnlyBtn.isSelected
        alwaysOnEntries.foreach { (form, pane) =>
          val matchesQuery = q.isEmpty ||
            form.plugin.name.toLowerCase(java.util.Locale.ROOT).contains(q) ||
            form.plugin.id.toLowerCase(java.util.Locale.ROOT).contains(q) ||
            form.plugin.description.toLowerCase(java.util.Locale.ROOT).contains(q)
          val visible = (!onlyActive || active(form)) && matchesQuery
          pane.setVisible(visible)
          pane.setManaged(visible)
        }
        val noResults = !alwaysOnEntries.exists(_._2.isVisible)
        empty.setManaged(noResults)
        empty.setVisible(noResults)
      filterField.textProperty.addListener((_, _, _) => refreshExtensions())
      activeOnlyBtn.selectedProperty.addListener((_, _, _) => refreshExtensions())
      // Some extensions use a choice or strength instead of an "enabled" checkbox.
      alwaysOnEntries.foreach { (form, _) =>
        form.props.values.foreach(_.addListener((_, _, _) =>
          val on = form.isActive
          if active(form) != on then
            active.update(form, on)
            refreshExtensions()
        ))
      }
      refreshExtensions()
      groupPane
    }

  // ---- assembly ----------------------------------------------------------------------------------------
  val content: VBox =
    val v = new VBox(8)
    v.getStyleClass.add("generation-panel")
    v.setPadding(new Insets(10, 12, 16, 12))
    v.getChildren.addAll(problems, prompts.view)
    imageSection.foreach(v.getChildren.add)
    v.getChildren.addAll(sampling, batch)
    if mode == Mode.Txt2Img then v.getChildren.add(track("hires", ExtraSections.hires(ctx, vm, isExpanded("hires", false), plugins.form("hires_fix_tweaks"))))
    v.getChildren.add(track("controlnet", ExtraSections.controlNet(ctx, vm, isExpanded("controlnet", false))))
    extensions.foreach(v.getChildren.add)
    v.getChildren.addAll(script, advanced)
    v

  val node: ScrollPane =
    val sp = new ScrollPane(content)
    sp.setFitToWidth(true)
    sp.setHbarPolicy(ScrollPane.ScrollBarPolicy.NEVER)
    sp.getStyleClass.add("panel-scroll")
    VBox.setVgrow(sp, Priority.ALWAYS)
    sp
