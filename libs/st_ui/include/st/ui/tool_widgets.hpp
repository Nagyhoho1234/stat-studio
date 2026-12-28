#pragma once
// =============================================================================
//  st/ui/tool_widgets.hpp — StatReporter, StatGallery, Dashboard, StatWizard,
//  XmlScriptDialog, ExpressionEvaluatorDialog, PreferencesDialog
// =============================================================================

#include "st/app/app_service.hpp"
#include "st/engine/output.hpp"
#include "st/model/preferences.hpp"

#include <QDialog>
#include <QGridLayout>
#include <QLineEdit>
#include <QListWidget>
#include <QPlainTextEdit>
#include <QTextBrowser>
#include <QWidget>

#include <string>

namespace st::ui {

class StatReporterWidget : public QWidget {
    Q_OBJECT
public:
    explicit StatReporterWidget(QWidget* parent = nullptr);

    void appendEntry(const QString& title, const QString& html, const QString& procId);
    void clearAll();
    [[nodiscard]] QString combinedHtml() const;

private slots:
    void onExportHtml();

private:
    QTextBrowser* view_{nullptr};
    QString bodyHtml_;
};

class StatGalleryWidget : public QWidget {
    Q_OBJECT
public:
    explicit StatGalleryWidget(QWidget* parent = nullptr);

    void addPlot(const QString& title, const st::engine::PlotSpec& spec,
                 const st::model::GraphicsProfile& profile);
    void clearAll();

private:
    QGridLayout* grid_{nullptr};
    QWidget* container_{nullptr};
    int count_{0};
};

class DashboardWidget : public QWidget {
    Q_OBJECT
public:
    explicit DashboardWidget(QWidget* parent = nullptr);

    void addCard(const QString& title, const QString& alertStatus,
                 const QString& summary, const QString& procId,
                 const st::engine::PlotSpec& spec,
                 const st::model::GraphicsProfile& profile);
    void clearAll();

private:
    QGridLayout* grid_{nullptr};
    QWidget* container_{nullptr};
    int count_{0};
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
    const st::engine::ProcedureRegistry& registry_;
    QLineEdit* searchEdit_{nullptr};
    QListWidget* list_{nullptr};
    QTextBrowser* detail_{nullptr};
    std::string selectedId_;
};

class XmlScriptDialog : public QDialog {
    Q_OBJECT
public:
    explicit XmlScriptDialog(st::app::AppService& app, QWidget* parent = nullptr);

signals:
    void scriptExecuted(int proceduresRun, int errors);

private slots:
    void onSerializeSession();
    void onRunScript();
    void onOpenFile();
    void onSaveFile();

private:
    st::app::AppService& app_;
    QPlainTextEdit* editor_{nullptr};
    QPlainTextEdit* logView_{nullptr};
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

class PreferencesDialog : public QDialog {
    Q_OBJECT
public:
    explicit PreferencesDialog(st::model::SystemPreferences& prefs, QWidget* parent = nullptr);

private slots:
    void onSave();

private:
    st::model::SystemPreferences& prefs_;
    QWidget* sigDigits_{nullptr};
    QWidget* confLevel_{nullptr};
    QWidget* alphaSpin_{nullptr};
    QWidget* maxRows_{nullptr};
    QWidget* showGridX_{nullptr};
    QWidget* showGridY_{nullptr};
    QWidget* showLegend_{nullptr};
    QWidget* fontFamily_{nullptr};
};

}  // namespace st::ui
