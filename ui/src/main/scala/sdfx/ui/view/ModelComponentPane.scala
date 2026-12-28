package sdfx.ui.view

import javafx.beans.property.SimpleStringProperty
import javafx.collections.FXCollections
import javafx.scene.control.{ComboBox, TitledPane}
import javafx.scene.layout.{Region, VBox}
import javafx.stage.{FileChooser, Stage}
import sdfx.core.model.DiffusionProfile

/** Paths are kept in dialog-local properties until the user confirms Settings. */
private[ui] final class ModelComponentPane(owner: Stage, initial: Map[String, Map[String, String]]):
  private val profiles = DiffusionProfile.profiles
  private val fields = profiles.map { profile =>
    val saved = initial.getOrElse(profile.id, Map.empty)
    profile.id -> profile.slots.map(s => s.id -> new SimpleStringProperty(saved.getOrElse(s.id, ""))).toMap
  }.toMap

  def paths: Map[String, Map[String, String]] =
    val overrides = fields.map { (family, inputs) =>
      family -> inputs.map((key, input) => key -> input.get.trim).filter(_._2.nonEmpty)
    }.filter(_._2.nonEmpty)
    (initial -- fields.keys) ++ overrides

  private val family = new ComboBox[String](FXCollections.observableArrayList(profiles.map(_.label)*))
  family.setMinWidth(180)
  family.setPrefWidth(180)
  family.getSelectionModel.selectFirst()
  private val entries = new VBox(6)
  private val forms = profiles.map { profile =>
    profile.slots.map { slot =>
      val prop = fields(profile.id)(slot.id)
      val field = W.textField(prop)
      field.setPromptText("Automatic")
      val choose = W.button("Browse…", s"Choose ${slot.label}") {
        val chooser = new FileChooser()
        chooser.setTitle(s"${profile.label} · ${slot.label}")
        val filters = if slot.id == "tokenizer" then Seq("*.json") else Seq("*.safetensors", "*.sft", "*.gguf")
        chooser.getExtensionFilters.add(new FileChooser.ExtensionFilter(slot.label, filters*))
        Option(chooser.showOpenDialog(owner)).foreach(f => prop.set(f.getAbsolutePath))
      }
      val label = W.label(slot.label)
      label.setMinWidth(145)
      W.hbox(6, label, W.hgrow(field), choose, W.button("Auto", "Clear this override")(prop.set("")))
    }
  }
  private def refresh(): Unit = entries.getChildren.setAll(forms(family.getSelectionModel.getSelectedIndex.max(0))*)
  family.setOnAction(_ => refresh())
  refresh()
  private val help = W.label("Add the diffusion model folder to Checkpoints. Leave these fields blank to find matching files in text_encoders and vae beside it. Reload the model after changes.", "hint")
  help.setWrapText(true)
  help.setMinHeight(Region.USE_PREF_SIZE)
  val pane = new TitledPane("Model components", new VBox(8, W.hbox(10, family, W.hgrow(help)), entries))
  pane.setExpanded(false)
  pane.setAnimated(false)
