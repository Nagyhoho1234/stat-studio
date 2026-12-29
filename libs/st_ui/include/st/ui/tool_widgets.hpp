#pragma once
// =============================================================================
//  st/ui/tool_widgets.hpp — StatReporter, StatGallery, Dashboard, StatWizard,
//  XmlScriptDialog, ExpressionEvaluatorDialog, PreferencesDialog
// =============================================================================

#include "st/app/app_service.hpp"
#include "st/engine/output.hpp"
#include "st/model/preferences.hpp"
#include "st/ui/job_runner.hpp"

#include <QDialog>
#include <QFormLayout>
#include <QFrame>
#include <QGridLayout>
#include <QLabel>
#include <QLineEdit>
#include <QListWidget>
#include <QPlainTextEdit>
#include <QPointer>
#include <QProcess>
#include <QSpinBox>
#include <QTextBrowser>
#include <QPushButton>
#include <QWidget>

#include <memory>
#include <string>
#include <vector>

namespace st::ui {

class StatReporterWidget : public QWidget {
    Q_OBJECT
public:
    explicit StatReporterWidget(QWidget* parent = nullptr);

    void appendEntry(const QString& title, const QString& html, const QString& procId);
    void clearAll();
    [[nodiscard]] QString combinedHtml() const;

public slots:
    void onExportHtml();
    // These ask first and then emit the signals below.
    void onClear();
    void onRemoveEntry();

signals:
    void cleared();
    void entryRemoved(int index);

private:
    struct Entry {
        QString title;
        QString html;
    };
    void showEntries();

    QTextBrowser* view_{nullptr};
    std::vector<Entry> entries_;
};

// Scrolling two-column grid of cards that the user can remove.
class CardGridWidget : public QWidget {
    Q_OBJECT
public:
    explicit CardGridWidget(const QString& name, QWidget* parent = nullptr);

    void clearAll();
    [[nodiscard]] int cardCount() const noexcept { return static_cast<int>(cards_.size()); }
    void setGraphicsProfile(const st::model::GraphicsProfile& profile);

public slots:
    // Asks first, then empties the grid and emits cleared().
    void onClear();

signals:
    void cleared();
    void cardRemoved(int index);

protected:
    // Adds `card` with a remove button placed in `header`.
    void addCardFrame(QFrame* card, QHBoxLayout* header);
    QWidget* container_{nullptr};

private:
    void arrange();

    QString name_;
    QGridLayout* grid_{nullptr};
    std::vector<QFrame*> cards_;
};

class StatGalleryWidget : public CardGridWidget {
    Q_OBJECT
public:
    explicit StatGalleryWidget(QWidget* parent = nullptr);

    void addPlot(const QString& title, const st::engine::PlotSpec& spec,
                 const st::model::GraphicsProfile& profile);
};

class DashboardWidget : public CardGridWidget {
    Q_OBJECT
public:
    explicit DashboardWidget(QWidget* parent = nullptr);

    void addCard(const QString& title, const QString& alertStatus,
                 const QString& summary, const QString& procId,
                 const st::engine::PlotSpec& spec,
                 const st::model::GraphicsProfile& profile);
};

class StatWizardDialog : public QDialog {
    Q_OBJECT
public:
    explicit StatWizardDialog(const st::engine::ProcedureRegistry& registry,
                              QWidget* parent = nullptr);

    [[nodiscard]] std::string selectedProcedureId() const { return selectedId_; }

private slots:
    void refreshList(const QString& filter);
    void onAcceptSelected();

private:
    struct Entry {
        std::string id;
        QString label;
        QString searchText;
    };
    const st::engine::ProcedureRegistry& registry_;
    std::vector<Entry> entries_;
    QPushButton* runButton_{nullptr};
    QLineEdit* searchEdit_{nullptr};
    QListWidget* list_{nullptr};
    QTextBrowser* detail_{nullptr};
    std::string selectedId_;
};

class XmlScriptDialog : public QDialog {
    Q_OBJECT
public:
    explicit XmlScriptDialog(st::app::AppService& app, QWidget* parent = nullptr);

    bool loadFile(const QString& path);

signals:
    // After a run, whether or not the script itself was readable.
    void scriptExecuted(int proceduresRun, int errors);
    // After a successful run was stored in the session. The records from
    // run->base_analyses on belong to run->result->outputs, in the same order.
    void scriptCommitted(const std::shared_ptr<st::app::ScriptRun>& run);

private slots:
    void onSerializeSession();
    void onRunScript();
    void onOpenFile();
    void onSaveFile();

private:
    void execute(const std::string& xml, bool useApprovals);
    void finish(const std::shared_ptr<st::app::ScriptRun>& run);

    st::app::AppService& app_;
    QPlainTextEdit* editor_{nullptr};
    QPlainTextEdit* logView_{nullptr};
    QPushButton* runButton_{nullptr};
};

class ExpressionEvaluatorDialog : public QDialog {
    Q_OBJECT
public:
    explicit ExpressionEvaluatorDialog(st::app::AppService& app, QWidget* parent = nullptr);

signals:
    void columnCreated(std::size_t sheetIndex);

private slots:
    void onEvaluate();
    void onSaveAsColumn();

private:
    st::app::AppService& app_;
    QLineEdit* exprEdit_{nullptr};
    QLineEdit* colNameEdit_{nullptr};
    QTextBrowser* resultView_{nullptr};
};

// Rscript programs of the R versions installed in the usual places, newest first.
[[nodiscard]] QStringList installedRscripts();

class PreferencesDialog : public QDialog {
    Q_OBJECT
public:
    // `code`: where the interpreter settings are kept; without it they are not shown.
    explicit PreferencesDialog(st::model::SystemPreferences& prefs, QWidget* parent = nullptr,
                               st::engine::ExternalCodePolicy* code = nullptr);

private slots:
    void onSave();

private:
    void addExternalCode(QFormLayout* form);
    void testInterpreter(const QString& path, const QString& program);

    st::model::SystemPreferences& prefs_;
    st::engine::ExternalCodePolicy* code_;
    QLineEdit* pythonPath_{nullptr};
    QLineEdit* rPath_{nullptr};
    QSpinBox* scriptTimeout_{nullptr};
    QLabel* testResult_{nullptr};
    QPointer<QProcess> testProcess_;
    QWidget* sigDigits_{nullptr};
    QWidget* confLevel_{nullptr};
    QWidget* maxRows_{nullptr};
    QWidget* showGridX_{nullptr};
    QWidget* showGridY_{nullptr};
    QWidget* showLegend_{nullptr};
    QWidget* fontFamily_{nullptr};
    QLineEdit* seed_{nullptr};
};

}  // namespace st::ui
