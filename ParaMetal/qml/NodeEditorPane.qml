pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls
import QtQuick.Effects
import QtQuick.Layouts
import ParaMetal

Rectangle {
    id: root
    required property QtObject theme
    required property QtObject graphModel
    required property QtObject nodeInspector
    required property QtObject runtimeNotifier
    color: "transparent"

    function nodeIconFolder(typeId) {
        switch (String(typeId)) {
        case "heat_solve": return "HeatSystem"
        case "heat_probe": return "HeatProbe"
        case "model": return "Model"
        case "heat_model": return "HeatModel"
        case "fluid": return "Fluid"
        case "cfd": return "Cfd"
        case "remesh": return "Remesh"
        case "transform": return "Transform"
        case "voronoi": return "VoronoiSystem"
        case "mesh_points": return "Points"
        case "write": return "Write"
        case "merge": return "Merge"
        default: return ""
        }
    }

    function nodeIconSource(typeId) {
        const folder = nodeIconFolder(typeId)
        return folder.length > 0
            ? "../textures/icons/" + folder + "/128w/Artboard 1.png"
            : ""
    }

    SplitView {
        anchors.fill: parent
        orientation: Qt.Vertical
        handle: UiSplitterHandle {
            orientation: Qt.Vertical
        }

        Rectangle {
            id: inspectorPanel
            SplitView.preferredHeight: 380
            SplitView.minimumHeight: 150
            color: theme.panelBackground
            border.width: 1
            border.color: theme.subtleBorder

            ColumnLayout {
                anchors.fill: parent
                anchors.margins: 1
                spacing: 0

                ListView {
                    id: inspectorPanels
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                        clip: true
                        spacing: 0
                        boundsBehavior: Flickable.StopAtBounds
                        flickDeceleration: 4000
                        maximumFlickVelocity: 1200
                        model: root.nodeInspector
                        ScrollBar.vertical: ScrollBar {
                            policy: ScrollBar.AsNeeded
                        }

                        WheelHandler {
                            acceptedDevices: PointerDevice.Mouse | PointerDevice.TouchPad
                            onWheel: function(event) {
                                const step = event.pixelDelta.y !== 0
                                    ? event.pixelDelta.y
                                    : event.angleDelta.y * 0.35
                                const minY = inspectorPanels.originY
                                const maxY = minY + Math.max(0,
                                    inspectorPanels.contentHeight - inspectorPanels.height)
                                inspectorPanels.contentY = Math.max(minY,
                                    Math.min(maxY, inspectorPanels.contentY - step))
                                event.accepted = true
                            }
                        }

                        delegate: Rectangle {
                            id: panelDelegate
                            required property int nodeId
                            required property string title
                            required property string typeId
                            required property bool active
                            property bool collapsed: false

                            width: ListView.view ? ListView.view.width : 0
                            height: panelHeader.height
                                + (panelDelegate.collapsed ? 0 : panelContent.height) + 1
                            color: panelDelegate.active
                                ? root.theme.cardBackground
                                : root.theme.panelBackground

                            function titleText() {
                                return panelDelegate.title.length > 0
                                    ? panelDelegate.title
                                    : panelDelegate.typeId
                            }

                            function commitTitle() {
                                const trimmed = panelTitleField.text.trim()
                                if (trimmed.length === 0) {
                                    panelTitleField.text = titleText()
                                    return
                                }
                                if (trimmed !== panelDelegate.title) {
                                    root.nodeInspector.activateNode(panelDelegate.nodeId)
                                    root.graphModel.setNodeTitle(panelDelegate.nodeId, trimmed)
                                }
                            }

                            onTitleChanged: {
                                if (!panelTitleField.activeFocus) {
                                    panelTitleField.text = titleText()
                                }
                            }
                            onTypeIdChanged: {
                                if (!panelTitleField.activeFocus) {
                                    panelTitleField.text = titleText()
                                }
                            }
                            Component.onCompleted: panelTitleField.text = titleText()

                            Rectangle {
                                id: panelHeader
                                width: parent.width
                                height: 32
                                color: "transparent"

                                MouseArea {
                                    anchors.fill: parent
                                    z: -1
                                    onClicked: root.nodeInspector.activateNode(panelDelegate.nodeId)
                                }

                                RowLayout {
                                    anchors.fill: parent
                                    anchors.leftMargin: 6
                                    anchors.rightMargin: 8
                                    spacing: 6

                                    Item {
                                        Layout.preferredWidth: 20
                                        Layout.preferredHeight: 20
                                        Rectangle {
                                            anchors.fill: parent
                                            radius: 3
                                            color: panelCollapseMouse.containsMouse
                                                ? root.theme.hover : "transparent"
                                            Image {
                                                anchors.centerIn: parent
                                                width: 14
                                                height: 14
                                                source: "../textures/icons/Overlays/arrow/128w/Artboard 1.png"
                                                sourceSize.width: 14
                                                sourceSize.height: 14
                                                fillMode: Image.PreserveAspectFit
                                                smooth: true
                                                rotation: panelDelegate.collapsed ? -90 : 0
                                                opacity: panelCollapseMouse.containsMouse ? 1.0 : 0.85
                                            }
                                        }
                                        MouseArea {
                                            id: panelCollapseMouse
                                            anchors.fill: parent
                                            hoverEnabled: true
                                            cursorShape: Qt.PointingHandCursor
                                            onClicked: {
                                                panelDelegate.collapsed = !panelDelegate.collapsed
                                                if (!panelDelegate.collapsed) {
                                                    root.nodeInspector.activateNode(panelDelegate.nodeId)
                                                }
                                            }
                                        }
                                    }

                                    Image {
                                        visible: source.toString().length > 0
                                        source: root.nodeIconSource(panelDelegate.typeId)
                                        sourceSize.width: 22
                                        sourceSize.height: 22
                                        Layout.preferredWidth: visible ? 22 : 0
                                        Layout.preferredHeight: 22
                                        fillMode: Image.PreserveAspectFit
                                    }

                                    TextField {
                                        id: panelTitleField
                                        Layout.fillWidth: true
                                        Layout.maximumWidth: 320
                                        Layout.preferredHeight: 24
                                        selectByMouse: true
                                        color: root.theme.text
                                        font.family: root.theme.fontFamily
                                        font.pixelSize: root.theme.titleFontSize
                                        font.letterSpacing: 0.75
                                        leftPadding: 6
                                        rightPadding: 6
                                        background: Rectangle {
                                            radius: 3
                                            color: root.theme.inputBackground
                                            border.width: 1
                                            border.color: panelTitleField.activeFocus
                                                ? root.theme.accent : root.theme.subtleBorder
                                        }
                                        onEditingFinished: panelDelegate.commitTitle()
                                        onActiveFocusChanged: {
                                            if (activeFocus) {
                                                root.nodeInspector.activateNode(panelDelegate.nodeId)
                                            }
                                        }
                                    }

                                    Item { Layout.fillWidth: true }

                                    Item {
                                        Layout.preferredWidth: 20
                                        Layout.preferredHeight: 20
                                        Rectangle {
                                            anchors.fill: parent
                                            radius: 3
                                            color: panelCloseMouse.containsMouse
                                                ? root.theme.hover : "transparent"
                                            Image {
                                                anchors.centerIn: parent
                                                width: 12
                                                height: 12
                                                source: "../textures/icons/Menu/x/128w/Artboard 1.png"
                                                sourceSize.width: 12
                                                sourceSize.height: 12
                                                fillMode: Image.PreserveAspectFit
                                                smooth: true
                                                opacity: panelCloseMouse.containsMouse ? 1.0 : 0.7
                                            }
                                        }
                                        MouseArea {
                                            id: panelCloseMouse
                                            anchors.fill: parent
                                            hoverEnabled: true
                                            cursorShape: Qt.PointingHandCursor
                                            ToolTip.visible: containsMouse
                                            ToolTip.text: qsTr("Close panel")
                                            onClicked: root.nodeInspector.removeHistory(panelDelegate.nodeId)
                                        }
                                    }
                                }
                            }

                            NodeInspectorPane {
                                id: panelContent
                                visible: !panelDelegate.collapsed
                                y: panelHeader.height
                                width: parent.width
                                nodeId: panelDelegate.nodeId
                                theme: root.theme
                                graphModel: root.graphModel
                                inspectorModel: root.nodeInspector
                                runtimeNotifier: root.runtimeNotifier
                            }

                            Rectangle {
                                anchors.left: parent.left
                                anchors.right: parent.right
                                anchors.bottom: parent.bottom
                                height: 1
                                color: root.theme.subtleBorder
                            }
                        }
                }
            }

        }

        Rectangle {
            id: graphViewport
            SplitView.fillHeight: true
            color: theme.panelBackground
            border.width: 1
            border.color: theme.subtleBorder
            clip: true
            property int contextNodeId: 0
            property real createX: 0
            property real createY: 0

            NodeGraphCanvasItem {
                objectName: "nodeGraphCanvas"
                anchors.fill: parent
                anchors.margins: 1
                model: graphModel
                focus: true
                onCreateMenuRequested: function(graphX, graphY) {
                    graphViewport.createX = graphX
                    graphViewport.createY = graphY
                    createMenu.popup()
                }
                onNodeMenuRequested: function(nodeId) {
                    graphViewport.contextNodeId = nodeId
                    nodeMenu.popup()
                }
            }

            UiMenu {
                id: nodeMenu
                theme: root.theme
                Action {
                    text: qsTr("Display")
                    onTriggered: graphModel.toggleNodeDisplay(graphViewport.contextNodeId)
                }
                Action {
                    text: qsTr("Freeze")
                    onTriggered: graphModel.toggleNodeFrozen(graphViewport.contextNodeId)
                }
                UiMenuSeparator { theme: root.theme }
                Action {
                    text: qsTr("Delete")
                    onTriggered: graphModel.removeNode(graphViewport.contextNodeId)
                }
            }

            UiMenu {
                id: createMenu
                theme: root.theme
                Instantiator {
                    model: graphModel.nodeCategories
                    delegate: UiMenu {
                        id: categoryMenu
                        required property var modelData
                        theme: root.theme
                        title: modelData.name
                        Instantiator {
                            model: modelData.types
                            delegate: Action {
                                required property var modelData
                                text: modelData.name
                                onTriggered: graphModel.addNode(modelData.typeId, graphViewport.createX, graphViewport.createY)
                            }
                            onObjectAdded: function(index, object) { categoryMenu.insertAction(index, object) }
                            onObjectRemoved: function(index, object) { categoryMenu.removeAction(object) }
                        }
                    }
                    onObjectAdded: function(index, object) { createMenu.insertMenu(index, object) }
                    onObjectRemoved: function(index, object) { createMenu.removeMenu(object) }
                }
            }

            Row {
                anchors.left: parent.left
                anchors.bottom: parent.bottom
                anchors.margins: 12
                spacing: 18
                Repeater {
                    model: [
                        { icon: "mouse_middle", label: qsTr("Pan") },
                        { icon: "mouse_right", label: qsTr("Menu") },
                        { icon: "node_right", label: qsTr("Display") },
                        { icon: "node_left", label: qsTr("Freeze") }
                    ]
                    Row {
                        required property var modelData

                        spacing: 14
                        Image {
                            width: 20; height: 20
                            source: "../textures/icons/NodeGraph_nav/" + modelData.icon + "/128w/Artboard 1.png"
                            sourceSize.width: width
                            sourceSize.height: height
                            fillMode: Image.PreserveAspectFit
                            layer.enabled: true
                            layer.effect: MultiEffect {
                                colorization: 1.0
                                colorizationColor: theme.navigationText
                            }
                        }
                        Text {
                            anchors.verticalCenter: parent.verticalCenter
                            text: modelData.label
                            color: theme.navigationText
                            font.family: theme.fontFamily
                            font.pixelSize: theme.descriptionFontSize
                            font.weight: Font.Light
                        }
                    }
                }
            }
        }
    }
}
